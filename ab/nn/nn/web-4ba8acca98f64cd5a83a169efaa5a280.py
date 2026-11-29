import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth."""
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class SqueezeExcite(nn.Module):
    def __init__(self, in_ch, reduction=8):
        super(SqueezeExcite, self).__init__()
        hidden = max(8, in_ch // reduction)
        self.fc1 = nn.Conv2d(in_ch, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, in_ch, 1)

    def forward(self, x):
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.silu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale

class FractalParallelBlock(nn.Module):
    """
    A block that mimics the recursive/parallel structure of Model 1's FractalBlock
    but uses a simpler, fixed-depth parallel architecture with Squeeze-Excite gating.
    It splits the input into two parallel paths (Depthwise-Separable and Pointwise),
    applies SE gating to each, and sums them.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(FractalParallelBlock, self).__init__()
        
        # Path 1: Depthwise Separable (Spatial mixing)
        self.path1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.se1 = SqueezeExcite(channels)
        
        # Path 2: Pointwise (Channel mixing)
        self.path2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.se2 = SqueezeExcite(channels)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        out1 = self.se1(self.path1(x))
        out2 = self.se2(self.path2(x))
        
        # Parallel sum (like the join in FractalBlock)
        out = out1 + out2
        out = self.drop_path(out)
        
        # Residual connection
        out = out + x
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 32 -> 64 -> 128 -> 256
        # Using FractalParallelBlocks with Squeeze-Excite.
        # This combines the parallelism of Model 1, the efficiency of Model 2/3,
        # and the gating of Model 3, but in a new structural arrangement.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        self.stage1 = nn.Sequential(
            FractalParallelBlock(32, drop_path_prob=0.0),
            FractalParallelBlock(32, drop_path_prob=0.0),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            FractalParallelBlock(64, drop_path_prob=0.0),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            FractalParallelBlock(64, drop_path_prob=0.0),
            FractalParallelBlock(64, drop_path_prob=0.0),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            FractalParallelBlock(128, drop_path_prob=0.0),
        )
        
        # Stage 3: 128 -> 256
        self.stage3 = nn.Sequential(
            FractalParallelBlock(128, drop_path_prob=0.0),
            FractalParallelBlock(128, drop_path_prob=0.0),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            FractalParallelBlock(256, drop_path_prob=0.0),
        )
        
        # Head: 256 -> 512 (Expansion for better classification)
        self.head = nn.Sequential(
            FractalParallelBlock(256, drop_path_prob=0.0),
            nn.Conv2d(256, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.SiLU(inplace=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        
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