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

class FractalBlock(nn.Module):
    """
    A recursive fractal block inspired by Model 1.
    It splits the input into parallel branches (left and right) which are processed
    recursively and then merged. This provides a unique topology compared to
    standard residual or sequential blocks.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super(FractalBlock, self).__init__()
        self.depth = depth
        self.channels = channels
        
        # Base case: Depthwise Separable Conv + BN + SiLU
        self.base_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        if depth > 1:
            self.left = FractalBlock(depth - 1, channels, drop_prob)
            self.right = FractalBlock(depth - 1, channels, drop_prob)
            self.drop_path = DropPath(drop_prob)
        else:
            self.drop_path = DropPath(drop_prob)

    def forward(self, x):
        if self.depth == 1:
            out = self.base_conv(x)
            return self.drop_path(out)
        
        # Parallel processing
        out_left = self.left(x)
        out_right = self.right(x)
        
        # Merge: Simple average (or could be concat+conv, but avg is cheaper and stable)
        merged = (out_left + out_right) / 2.0
        
        # Apply drop path to the merged result to regularize the fractal structure
        return self.drop_path(merged)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48 -> 96 -> 192 -> 384
        # This matches the successful progression of Design 1 but uses FractalBlocks
        # instead of GatedResidualBlocks.
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        # Use FractalBlock depth=2 for complexity without exploding params.
        # 48 channels * (3*3*48 + 1*1*48) * 2 branches * 2 levels?
        # Let's estimate params for FractalBlock(depth=2, C=48):
        # Base: 3*3*48 + 1*1*48 = 432 + 48 = 480 weights per conv layer.
        # 2 convs per base -> ~960 weights.
        # Depth 2 has 2 depth-1 blocks (each is a base) -> 2 * 960 = 1920.
        # Plus BNs.
        # This is very small. We can afford depth=3 or 4.
        
        # Let's use depth=3 for the first stage to add depth.
        self.stage1 = nn.Sequential(
            FractalBlock(3, 48, drop_prob=0.0),
            FractalBlock(3, 48, drop_prob=0.0),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            FractalBlock(3, 96, drop_prob=0.0),
            FractalBlock(3, 96, drop_prob=0.0),
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            FractalBlock(3, 96, drop_prob=0.0),
            FractalBlock(3, 96, drop_prob=0.0),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            FractalBlock(3, 192, drop_prob=0.0),
            FractalBlock(3, 192, drop_prob=0.0),
        )
        
        # Stage 3: 192 -> 384
        self.stage3 = nn.Sequential(
            FractalBlock(3, 192, drop_prob=0.0),
            FractalBlock(3, 192, drop_prob=0.0),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            FractalBlock(3, 384, drop_prob=0.0),
            FractalBlock(3, 384, drop_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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