import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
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

class FractalDropPath(nn.Module):
    """
    Aggregates multiple branch outputs by randomly dropping branches during training
    and averaging the rest. This enforces redundancy and robustness.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: list) -> torch.Tensor:
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        
        n = len(inputs)
        if n == 0:
            return None
            
        # Mask for branches
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        
        # Ensure at least one branch survives
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
            
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive fractal block. 
    Base case (depth 1): Depthwise-Separable Conv + BN + SiLU.
    Recursive case: Splits input into Left and Right branches (each is a smaller FractalBlock),
    processes them, and joins via FractalDropPath.
    This creates a tree of parallel processing paths.
    """
    def __init__(self, depth: int, channels: int, drop_prob: float = 0.0):
        super().__init__()
        self.depth = depth
        self.channels = channels
        
        # Base processing unit: Efficient DWS + BN + Act
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        if depth > 1:
            self.left = FractalBlock(depth - 1, channels, drop_prob)
            self.right = FractalBlock(depth - 1, channels, drop_prob)
            self.join = FractalDropPath(drop_prob)
        else:
            self.left = None
            self.right = None
            self.join = None

    def forward(self, x):
        if self.depth == 1:
            # Base: DWS
            out = self.conv_dw(x)
            out = self.conv_pw(out)
            out = self.bn(out)
            out = self.act(out)
            return out
        
        # Recursive: Branch and Join
        out_left = self.left(x)
        out_right = self.right(x)
        return self.join([out_left, out_right])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input size
        if len(in_shape) == 3:
            # Assume (C, H, W) or (H, W, C). CIFAR is usually (3, 32, 32) or (32, 32, 3).
            # If in_shape[0] is 3, it's (C, H, W). If in_shape[-1] is 3, it's (H, W, C).
            if in_shape[0] == 3:
                in_channels = in_shape[0]
                h = in_shape[1]
                w = in_shape[2]
            else:
                in_channels = in_shape[2]
                h = in_shape[0]
                w = in_shape[1]
        else:
            in_channels = 3
            h = w = 32

        # Channel progression: 32 -> 64 -> 128 -> 256
        # Avoids 64-128-256-512.
        # Starts small to preserve spatial resolution for longer.
        
        # Stem: 3 -> 32
        # No pooling here to keep 32x32.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64 (Downsample 2x)
        # Uses Fractal Blocks for feature extraction
        self.stage1 = nn.Sequential(
            # Transition
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            # Fractal Blocks (Depth 2 means 2 levels of recursion? No, depth=2 means 1 split.
            # Let's use Depth 2 for balance. 
            # Depth 1: DWS
            # Depth 2: Left(DWS), Right(DWS) -> Join
            # This effectively doubles the capacity per block without huge params.
            FractalBlock(depth=2, channels=64, drop_prob=0.1),
            FractalBlock(depth=2, channels=64, drop_prob=0.1),
        )
        
        # Stage 2: 64 -> 128 (Downsample 2x)
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            FractalBlock(depth=2, channels=128, drop_prob=0.2),
            FractalBlock(depth=2, channels=128, drop_prob=0.2),
        )
        
        # Stage 3: 128 -> 256 (Downsample 2x)
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            FractalBlock(depth=2, channels=256, drop_prob=0.3),
            FractalBlock(depth=2, channels=256, drop_prob=0.3),
        )
        
        # Stage 4: 256 -> 256 (No downsample, deeper processing)
        # This helps with 8x8 features.
        self.stage4 = nn.Sequential(
            FractalBlock(depth=2, channels=256, drop_prob=0.3),
            FractalBlock(depth=2, channels=256, drop_prob=0.3),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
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