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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block from Model 1.
    Structure: Left branch (recursive) vs Right branch (sequential recursive).
    Joined via FractalDropPath (averaging active branches).
    This creates a deep, tree-like receptive field with parameter sharing in the recursion depth.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super().__init__()
        self.depth = depth
        self.channels = channels
        
        # Leaf node: Depthwise Separable Conv + BN + SiLU
        # Using Depthwise Separable to keep params low but receptive field wide
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        # Recursion
        if self.depth > 1:
            self.left = FractalBlock(self.depth - 1, channels, drop_prob)
            self.right_1 = FractalBlock(self.depth - 1, channels, drop_prob)
            self.right_2 = FractalBlock(self.depth - 1, channels, drop_prob)
            self.join = FractalDropPath(drop_prob)
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None
            self.join = None

    def forward(self, x):
        # Process leaf: DW Conv -> PW Conv -> BN -> Act
        out = self.conv_dw(x)
        out = self.conv_pw(out)
        out = self.bn(out)
        out = self.act(out)
        
        if self.depth == 1:
            return out
        
        # Recurse
        out_left = self.left(x)
        # Right branch is sequential composition of two recursive blocks
        out_right_1 = self.right_1(x)
        out_right_2 = self.right_2(out_right_1)
        
        return self.join([out_left, out_right_2])

class FractalDropPath(nn.Module):
    """
    Joins branches by averaging active ones.
    During training, randomly drops branches to enforce robustness (similar to DropPath but on branches).
    """
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs):
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        
        n = len(inputs)
        # Ensure at least one branch is active
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        
        active_inputs = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active_inputs).mean(dim=0)

class GatedSpatialBlock(nn.Module):
    """
    Block from Model to Improve (GatedResidualBlock) but refined.
    Uses a gating mechanism to modulate the residual stream.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super().__init__()
        # Main path: Standard 3x3 Conv (not depthwise, to allow more mixing in this specific block type)
        # We use a "Wide" conv here to contrast with the Fractal depth
        self.conv_main = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn_main = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        # Gate path: 1x1 Conv
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        out = self.conv_main(x)
        out = self.bn_main(out)
        out = self.act(out)
        
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        
        # Residual with Gating
        out = identity + (out * gate)
        return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input size is expected to be 32x32 for CIFAR, but we derive from in_shape if possible
        # in_shape is usually (C, H, W) or (H, W, C). Let's assume standard CIFAR (3, 32, 32)
        
        # Architecture Design:
        # We combine the "Fractal" depth of Model 1 with the "Gated" stability of the Model to Improve.
        # We avoid the standard 64-128-256-512 progression.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32 spatial
        # Use Fractal Block (Depth 2) for deep local feature extraction
        # Then a Gated Block for stabilization
        self.stage1 = nn.Sequential(
            FractalBlock(depth=2, channels=32, drop_prob=0.0),
            GatedSpatialBlock(channels=32, drop_path_prob=0.0),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Stage 2: 64 channels, 16x16 spatial
        # Fractal Block (Depth 3)
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            FractalBlock(depth=3, channels=64, drop_prob=0.1),
            GatedSpatialBlock(channels=64, drop_path_prob=0.1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Stage 3: 128 channels, 8x8 spatial
        # Fractal Block (Depth 4) - Deep recursive structure
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            FractalBlock(depth=4, channels=128, drop_prob=0.2),
            GatedSpatialBlock(channels=128, drop_path_prob=0.2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Stage 4: 256 channels, 4x4 spatial
        # Final Fractal Block (Depth 3) to keep receptive field global-ish but param efficient
        self.stage4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            FractalBlock(depth=3, channels=256, drop_prob=0.3),
            GatedSpatialBlock(channels=256, drop_path_prob=0.3),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, n_classes)
        )
        
        self.to(device)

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