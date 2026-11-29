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

class FractalBranch(nn.Module):
    """
    Recursive branch inspired by Model 1.
    n=1: Depthwise Conv -> BN -> SiLU
    n>1: Left = FractalBranch(n-1), Right = FractalBranch(n-1) -> FractalBranch(n-1)
    Join: Average with stochastic depth.
    """
    def __init__(self, n, channels, drop_prob):
        super(FractalBranch, self).__init__()
        self.n = n
        self.channels = channels
        
        # Base case: Depthwise separable conv (DW 3x3 + PW 1x1)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        if self.n > 1:
            self.left = FractalBranch(self.n - 1, channels, drop_prob)
            self.right_1 = FractalBranch(self.n - 1, channels, drop_prob)
            self.right_2 = FractalBranch(self.n - 1, channels, drop_prob)
            self.drop_path = DropPath(drop_prob)
        else:
            # No drop path on leaves to keep it simple and stable
            self.drop_path = nn.Identity()

    def forward(self, x):
        # Compute base transformation for this node
        base_out = self.dw_conv(x)
        base_out = self.bn(base_out)
        base_out = self.act(base_out)
        base_out = self.pw_conv(base_out)
        
        if self.n == 1:
            return base_out
        
        # Recursive structure
        left_out = self.left(x)
        right_out = self.right_2(self.right_1(x))
        
        # Join: Average of left, right, and the base_out (which acts as a direct path/skip)
        # This creates a "Fractal" topology where depth is explored in parallel
        combined = (left_out + right_out + base_out) / 3.0
        
        return self.drop_path(combined)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 40 -> 80 -> 160 -> 320
        # This is distinct from 64-128-256-512 and 48-96-192-384.
        
        # Stem: 3 -> 40
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 40, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 -> 80
        # Use FractalBranch with depth 2
        self.stage1 = nn.Sequential(
            FractalBranch(2, 40, drop_prob=0.0),
            FractalBranch(2, 40, drop_prob=0.0),
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True),
            FractalBranch(2, 80, drop_prob=0.0),
            FractalBranch(2, 80, drop_prob=0.0),
        )
        
        # Stage 2: 80 -> 160
        self.stage2 = nn.Sequential(
            FractalBranch(2, 80, drop_prob=0.0),
            FractalBranch(2, 80, drop_prob=0.0),
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
            FractalBranch(2, 160, drop_prob=0.0),
            FractalBranch(2, 160, drop_prob=0.0),
        )
        
        # Stage 3: 160 -> 320
        self.stage3 = nn.Sequential(
            FractalBranch(2, 160, drop_prob=0.0),
            FractalBranch(2, 160, drop_prob=0.0),
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True),
            FractalBranch(2, 320, drop_prob=0.0),
            FractalBranch(2, 320, drop_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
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