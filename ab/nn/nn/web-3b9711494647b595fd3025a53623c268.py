import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SEBlock(nn.Module):
    def __init__(self, c, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c, c // reduction, bias=False),
            nn.GELU(),
            nn.Linear(c // reduction, c, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class GatedBlock(nn.Module):
    """
    A block that uses a parallel path with a gating mechanism.
    Input -> [Main Path (3x3 Conv + BN + GELU)] and [Gate Path (1x1 Conv + BN + GELU)]
    The Main Path output is multiplied by the Gate Path output (Hadamard product).
    Then a 1x1 projection.
    """
    def __init__(self, c, use_se=True):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU()
        )
        self.proj = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c)
        )
        self.se = SEBlock(c) if use_se else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        # Parallel paths
        h_main = self.main(x)
        h_gate = self.gate(x)
        
        # Gating: Multiply main features by gate
        h = h_main * h_gate
        
        # Project and normalize
        h = self.proj(h)
        h = self.se(h)
        h = self.act(h)
        
        # Residual connection
        return x + h

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture: "Gated-Flow"
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (2 GatedBlocks)
        # Stage 2: 128 channels, 16x16 (2 GatedBlocks)
        # Stage 3: 256 channels, 8x8 (2 GatedBlocks)
        # Stage 4: 512 channels, 4x4 (2 GatedBlocks)
        
        # Note: 512 channels at 4x4 is heavy but manageable.
        # Params check:
        # Stem: 3*64*9 + 64 = 1728
        # S1: 2 * (64*64*9 + 64*64 + 64*64 + 64*64 + SE) ~ 2 * (36k + 4k + 4k + 4k + 128) ~ 90k
        # S2: 2 * (128*128*9 + 128*128 + 128*128 + 128*128 + SE) ~ 2 * (147k + 16k + 16k + 16k + 256) ~ 360k
        # S3: 2 * (256*256*9 + 256*256 + 256*256 + 256*256 + SE) ~ 2 * (590k + 65k + 65k + 65k + 512) ~ 1.4M
        # S4: 2 * (512*512*9 + 512*512 + 512*512 + 512*512 + SE) ~ 2 * (2.36M + 262k + 262k + 262k + 1024) ~ 5.9M
        # Total ~ 7.8M. Too high.
        
        # Adjusting channels to fit under 5M:
        # Stem: 3 -> 48
        # S1: 48 (2 blocks)
        # S2: 96 (2 blocks)
        # S3: 192 (2 blocks)
        # S4: 384 (1 block)
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU()
        )
        
        self.stage1 = nn.Sequential(
            GatedBlock(48),
            GatedBlock(48)
        )
        
        # Downsample 32 -> 16
        self.down1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        
        self.stage2 = nn.Sequential(
            GatedBlock(96),
            GatedBlock(96)
        )
        
        # Downsample 16 -> 8
        self.down2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        
        self.stage3 = nn.Sequential(
            GatedBlock(192),
            GatedBlock(192)
        )
        
        # Downsample 8 -> 4
        self.down3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        self.stage4 = nn.Sequential(
            GatedBlock(384)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(384, n_classes)
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        x = self.down3(x)
        x = self.stage4(x)
        x = self.head(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        
        # AdamW with momentum mapped to beta1
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=prm['lr'],
            betas=(prm['momentum'], 0.999),
            weight_decay=1e-4
        )
        
        # Store batch size
        self.batch_size = prm.get('batch', 128)
        
        return self.optimizer

    def learn(self, train_data):
        self.train()
        
        try:
            total_steps = len(train_data)
        except (TypeError, AttributeError):
            total_steps = 1000
        
        # Cosine schedule within 1 epoch
        # Start at lr, end at 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=0.0
        )
        
        for i, (inputs, labels) in enumerate(train_data):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            
            self.optimizer.step()
            scheduler.step()