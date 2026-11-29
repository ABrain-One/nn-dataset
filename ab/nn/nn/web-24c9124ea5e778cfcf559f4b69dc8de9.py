import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth (Drop Path)"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class FractalJoin(nn.Module):
    """
    Adaptive averaging of a list of tensors, with stochastic path dropping during training.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return torch.stack(inputs).mean(dim=0)
        
        n = len(inputs)
        # Ensure at least one path is kept
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive fractal block.
    Base case (n=1): Depthwise Separable Conv (DW + PW) + BN + SiLU.
    Recursive case: Splits into Left and Right (serial) branches, processes them, and joins.
    """
    def __init__(self, n_columns: int, channels: int, drop_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Base processing unit: Depthwise Separable
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.join = FractalJoin(drop_prob=drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_columns == 1:
            out = self.conv_dw(x)
            out = self.bn_dw(out)
            out = self.act(out)
            out = self.conv_pw(out)
            out = self.bn_pw(out)
            out = self.act(out)
            return out
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class GatedResidualBlock(nn.Module):
    """
    A block that uses a gating mechanism to control the residual stream.
    It processes the input through a depthwise separable conv path and a 1x1 path,
    combines them, and then applies a sigmoid gate to the residual connection.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(GatedResidualBlock, self).__init__()
        self.channels = channels
        
        # Main processing path: Depthwise Separable
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        
        # Gating path
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()
        
        self.drop_path = nn.Identity()
        if drop_path_prob > 0.0:
            self.drop_path = DropPath(drop_path_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        # Process
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act(out)
        
        out = self.pw_conv(out)
        out = self.bn2(out)
        
        # Gate
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        
        # Combine: Identity + (Out * Gate)
        out = identity + (out * gate)
        
        return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Robust input channel derivation
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Channel progression: 32 -> 64 -> 128 -> 256
        # This is distinct from 64-128-256-512 and 48-96-192-384.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels, 32x32 spatial
        # Uses Fractal Blocks (from Model 1)
        # Depth 2 Fractal blocks
        self.stage1 = nn.Sequential(
            FractalBlock(n_columns=2, channels=32, drop_prob=0.0),
            FractalBlock(n_columns=2, channels=32, drop_prob=0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 32 -> 64
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels, 16x16 spatial
        # Uses Efficient Blocks (from MobileNet-like design, efficient for 1 epoch)
        # Expand ratio 4
        self.stage2 = nn.Sequential(
            GatedResidualBlock(channels=64, drop_path_prob=0.0),
            GatedResidualBlock(channels=64, drop_path_prob=0.0),
            GatedResidualBlock(channels=64, drop_path_prob=0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 64 -> 128
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels, 8x8 spatial
        # Uses a mix of Fractal and Efficient? 
        # Let's use Fractal again for diversity, but deeper?
        # Or just Efficient. Let's use Efficient for stability in high channels.
        self.stage3 = nn.Sequential(
            GatedResidualBlock(channels=128, drop_path_prob=0.0),
            GatedResidualBlock(channels=128, drop_path_prob=0.0),
            GatedResidualBlock(channels=128, drop_path_prob=0.0),
            nn.AvgPool2d(2)
        )
        
        # Transition 128 -> 256
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels, 4x4 spatial
        # Final stage: Use a simple conv block to squeeze features
        self.stage4 = nn.Sequential(
            GatedResidualBlock(channels=256, drop_path_prob=0.0),
            GatedResidualBlock(channels=256, drop_path_prob=0.0),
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