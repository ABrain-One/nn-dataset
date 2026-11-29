import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SepConv(nn.Module):
    def __init__(self, channels):
        super(SepConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return self.conv(x)

class RecBlock(nn.Module):
    def __init__(self, depth, channels, se_reduction=8):
        super(RecBlock, self).__init__()
        self.depth = depth
        self.channels = channels
        
        if depth == 1:
            self.block = SepConv(channels)
            self.use_se = False
        else:
            self.left = RecBlock(depth - 1, channels, se_reduction)
            self.right = RecBlock(depth - 1, channels, se_reduction)
            # Lightweight SE for the joined output
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(channels, max(1, channels // se_reduction)),
                nn.SiLU(inplace=True),
                nn.Linear(max(1, channels // se_reduction), channels),
                nn.Sigmoid()
            )
            self.use_se = True

    def forward(self, x):
        if self.depth == 1:
            return self.block(x)
        
        out_left = self.left(x)
        out_right = self.right(x)
        out = out_left + out_right
        
        if self.use_se:
            b, c, _, _ = out.size()
            y = self.avg_pool(out).view(b, c)
            y = self.fc(y).view(b, c, 1, 1)
            out = out * y
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 32, 64, 128, 256
        # Distinct from 64-128-256-512 and 48-96-192-384
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32
        self.stage1 = nn.Sequential(
            RecBlock(depth=2, channels=32),
            RecBlock(depth=2, channels=32)
        )
        
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels, 16x16
        self.stage2 = nn.Sequential(
            RecBlock(depth=2, channels=64),
            RecBlock(depth=2, channels=64),
            RecBlock(depth=2, channels=64)
        )
        
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8
        # Increased depth to 3 for more complexity
        self.stage3 = nn.Sequential(
            RecBlock(depth=3, channels=128),
            RecBlock(depth=3, channels=128),
            RecBlock(depth=3, channels=128),
            RecBlock(depth=3, channels=128)
        )
        
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4
        self.stage4 = nn.Sequential(
            RecBlock(depth=2, channels=256),
            RecBlock(depth=2, channels=256)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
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