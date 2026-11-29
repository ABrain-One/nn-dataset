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
    def __init__(self, channels, reduction_ratio=4):
        super(SqueezeExcite, self).__init__()
        hidden_dim = max(8, int(channels // reduction_ratio))
        self.fc1 = nn.Linear(channels, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, channels)
        self.act = nn.SiLU(inplace=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        # Global Average Pooling
        y = x.mean(dim=(2, 3))
        y = self.act(self.fc1(y))
        y = self.gate(self.fc2(y))
        return x * y.view(b, c, 1, 1)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block inspired by Model 1.
    Structure: 
    If n_columns == 1: Depthwise Conv -> Pointwise Conv -> BN -> SiLU
    Else: Left (Fractal) and Right (Series of 2 Fractals)
    Join: Average of Left and Right outputs (with optional DropPath)
    """
    def __init__(self, n_columns, channels, drop_prob=0.0):
        super(FractalBlock, self).__init__()
        self.n_columns = int(n_columns)
        self.channels = int(channels)
        
        # Leaf Block: Depthwise Separable Conv
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.drop_path = DropPath(drop_prob)
        else:
            self.drop_path = nn.Identity()

    def forward(self, x):
        if self.n_columns == 1:
            out = self.conv_dw(x)
            out = self.conv_pw(out)
            out = self.bn(out)
            out = self.act(out)
            return out
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Join: Average
        out = (out_left + out_right) / 2.0
        out = self.drop_path(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 32 -> 64 -> 128
        # Reduced channels and blocks to fit under 5M parameters.
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        # 2 Fractal Blocks at 32, then Downsample to 64, then 2 Fractal Blocks at 64
        self.stage1 = nn.Sequential(
            FractalBlock(2, 32, drop_prob=0.0),
            FractalBlock(2, 32, drop_prob=0.0),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            FractalBlock(2, 64, drop_prob=0.0),
            FractalBlock(2, 64, drop_prob=0.0),
        )
        
        # Stage 2: 64 -> 128
        self.stage2 = nn.Sequential(
            FractalBlock(2, 64, drop_prob=0.0),
            FractalBlock(2, 64, drop_prob=0.0),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            FractalBlock(2, 128, drop_prob=0.0),
            FractalBlock(2, 128, drop_prob=0.0),
        )
        
        # Squeeze-Excite Head before Global Pooling
        self.se = SqueezeExcite(128, reduction_ratio=4)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        
        # Apply Squeeze-Excite
        x = self.se(x)
        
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