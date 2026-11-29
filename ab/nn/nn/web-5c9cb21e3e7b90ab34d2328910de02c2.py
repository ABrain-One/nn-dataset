import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List

# --- MANDATORY FOR EVAL ENGINE ---
def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper: Stochastic Depth (DropPath) ---
class DropPath(nn.Module):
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

# --- Core Block: Hierarchical Fractal with Gating ---
class FractalGatedBlock(nn.Module):
    def __init__(self, depth: int, channels: int, drop_prob: float = 0.0):
        super().__init__()
        self.depth = depth
        self.channels = channels
        
        # Shared processing path for the fractal branches
        # Depthwise Conv -> BN -> SiLU -> Pointwise Conv -> BN -> SiLU
        self.process = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        
        # Gating mechanism: 1x1 Conv + Sigmoid
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        self.drop_path = DropPath(drop_prob)
        
        # Recursive branches
        if depth > 1:
            self.branch_a = FractalGatedBlock(depth - 1, channels, drop_prob)
            self.branch_b = FractalGatedBlock(depth - 1, channels, drop_prob)
        else:
            self.branch_a = None
            self.branch_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        if self.depth == 1:
            out = self.process(x)
        else:
            out_a = self.branch_a(x)
            out_b = self.branch_b(x)
            # Average the two parallel paths
            out = (out_a + out_b) / 2.0
            # Apply the shared processing to the joined result? 
            # In the previous logic, we decided 'process' is only for depth==1.
            # But for depth > 1, we just join. 
            # Wait, if depth > 1, we don't have a 'process' call in the current flow?
            # Let's check the structure.
            # If depth > 1, we recurse. The recursion handles its own processing.
            # So 'out' is the result of the recursive branches.
            # We need to ensure that if depth > 1, we don't double process.
            # The current code structure:
            # if depth == 1: out = process(x)
            # else: out = (branch_a(x) + branch_b(x)) / 2
            # This looks correct.
            
        # Compute update relative to identity
        update = out - identity
        
        # Apply Gating to the update
        gate_val = self.gate(identity)
        gated_update = gate_val * update
        
        final_out = identity + gated_update
        return self.drop_path(final_out)

# --- Main Network ---
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_channels = in_shape[1] if len(in_shape) == 3 else 3
        
        # Channel Progression: 32 -> 64 -> 128 -> 256
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        
        # Stage 1: 32 channels, 32x32 spatial
        self.stage1 = nn.Sequential(
            FractalGatedBlock(depth=2, channels=32, drop_prob=0.0),
            FractalGatedBlock(depth=2, channels=32, drop_prob=0.0),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        
        # Stage 2: 64 channels, 16x16 spatial
        self.stage2 = nn.Sequential(
            FractalGatedBlock(depth=2, channels=64, drop_prob=0.0),
            FractalGatedBlock(depth=2, channels=64, drop_prob=0.0),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        
        # Stage 3: 128 channels, 8x8 spatial
        self.stage3 = nn.Sequential(
            FractalGatedBlock(depth=3, channels=128, drop_prob=0.0),
            FractalGatedBlock(depth=3, channels=128, drop_prob=0.0),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
        )
        
        # Stage 4: 256 channels, 4x4 spatial
        self.stage4 = nn.Sequential(
            FractalGatedBlock(depth=2, channels=256, drop_prob=0.0),
            FractalGatedBlock(depth=2, channels=256, drop_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, n_classes),
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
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