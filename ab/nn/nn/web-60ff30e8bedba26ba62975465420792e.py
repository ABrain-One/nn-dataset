import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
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

class FractalJoin(nn.Module):
    """
    Joins two tensors of the same shape by averaging them.
    During training, it applies a stochastic mask to the inputs before averaging,
    acting as a form of structural dropout (similar to Model 1's FractalDropPath).
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        
        n = len(inputs)
        # Bernoulli mask for each branch
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        
        # Ensure at least one branch is active
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
            
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    A recursive fractal block.
    n_columns=1: Standard Depthwise Separable Convolution.
    n_columns>1: Splits into Left and Right branches (each recursively fractal),
                 combines them via FractalJoin, and applies a final Depthwise Separable Conv.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float = 0.0):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Core processing: Depthwise Conv -> Pointwise Conv -> BN -> SiLU
        self.conv_seq = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalJoin(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv_seq(x)
        
        out_left = self.left(x)
        # Right branch is a sequential composition of two fractal blocks
        out_right = self.right_2(self.right_1(x))
        
        # Combine branches
        combined = self.join([out_left, out_right])
        
        # Apply final processing to the combined result
        return self.conv_seq(combined)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10

        # Architecture Design:
        # Stem: 3 -> 48
        # Stage 1: 48 (2 blocks), Downsample to 96
        # Stage 2: 96 (2 blocks), Downsample to 192
        # Stage 3: 192 (2 blocks), Downsample to 384
        # Head: GAP -> FC
        
        # We use FractalBlocks with n_columns=2.
        # This creates a recursive structure:
        # Block(n=2) -> [ Left(n=1), Right(n=1->n=1) ] -> Join -> Conv
        # This is distinct from the model to improve (Gated Residual) and Model 1 (which used n=3 and different channel progression).
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )

        # Stage 1: 48 channels
        self.stage1_blocks = nn.Sequential(
            FractalBlock(2, 48, 0.0),
            FractalBlock(2, 48, 0.0),
        )
        self.stage1_down = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )

        # Stage 2: 96 channels
        self.stage2_blocks = nn.Sequential(
            FractalBlock(2, 96, 0.0),
            FractalBlock(2, 96, 0.0),
        )
        self.stage2_down = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )

        # Stage 3: 192 channels
        self.stage3_blocks = nn.Sequential(
            FractalBlock(2, 192, 0.0),
            FractalBlock(2, 192, 0.0),
        )
        self.stage3_down = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )

        # Final Stage: 384 channels (No downsample, just process)
        self.stage4_blocks = nn.Sequential(
            FractalBlock(2, 384, 0.0),
            FractalBlock(2, 384, 0.0),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self._initialize_weights()
        self.to(device)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        
        x = self.stage1_blocks(x)
        x = self.stage1_down(x)
        
        x = self.stage2_blocks(x)
        x = self.stage2_down(x)
        
        x = self.stage3_blocks(x)
        x = self.stage3_down(x)
        
        x = self.stage4_blocks(x)
        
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