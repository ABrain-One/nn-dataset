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

class FractalBlock(nn.Module):
    """
    Recursive fractal block from Model 1.
    n=1: Depthwise Conv -> Pointwise Conv -> BN -> SiLU
    n>1: Parallel branches (Left, Right) -> FractalDropPath -> Average
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        activation_layer = nn.SiLU(inplace=True)
        # Depthwise Separable Conv
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)

        # Assemble Convolutional Sequence
        self.conv = nn.Sequential(
            conv_layer,
            norm_layer,
            activation_layer
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input size to determine spatial dimensions if needed, 
        # though we use AdaptiveAvgPool so exact size is flexible.
        # We assume standard CIFAR-10 32x32 for spatial logic if needed, 
        # but the architecture is resolution-agnostic due to adaptive pooling.
        
        # Channel Progression: Avoiding 64-128-256-512.
        # Using a progression that starts low to preserve spatial resolution longer.
        # 48 -> 96 -> 192 -> 384
        # This matches the "Model to Improve" channels but we change the block structure
        # from GatedResidual to Fractal (from Model 1) and add a SE-like attention head.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        # Fractal Block (n=3) at 48 channels
        self.block1 = FractalBlock(3, 48, 0.0)
        self.down1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        self.block2 = FractalBlock(3, 96, 0.0)
        
        # Stage 2: 96 -> 192
        self.block3 = FractalBlock(3, 96, 0.0)
        self.down2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        self.block4 = FractalBlock(3, 192, 0.0)
        
        # Stage 3: 192 -> 384
        self.block5 = FractalBlock(3, 192, 0.0)
        self.down3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        self.block6 = FractalBlock(3, 384, 0.0)
        
        # Squeeze-and-Excitation style Attention Head
        # This adds a lightweight global context mechanism before the final classification.
        # It is distinct from the standard GAP -> FC by explicitly modeling channel dependencies.
        # Note: SE operates on flattened features (1D), not spatial feature maps (4D).
        # FIX: The SE module now takes flattened (B, C) input, not (B, C, 1, 1).
        self.se = nn.Sequential(
            nn.Linear(384, 384 // 4), # Reduction ratio 4
            nn.SiLU(inplace=True),
            nn.Linear(384 // 4, 384),
            nn.Sigmoid()
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        # Initialize weights
        self._init_weights()
        
        self.to(device)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        
        x = self.block1(x)
        x = self.down1(x)
        x = self.block2(x)
        
        x = self.block3(x)
        x = self.down2(x)
        x = self.block4(x)
        
        x = self.block5(x)
        x = self.down3(x)
        x = self.block6(x)
        
        # Apply SE Attention
        # First, compute the global average pooled features (B, C, 1, 1) -> (B, C)
        pooled = self.global_pool(x)
        pooled = pooled.flatten(1)
        
        # Compute channel attention weights (B, C)
        # FIX: Input to SE is now (B, C)
        w = self.se(pooled)
        
        # Reshape weights to (B, C, 1, 1) to broadcast over spatial dimensions
        w = w.view(w.size(0), w.size(1), 1, 1)
        
        # Apply attention to the feature map
        x = x * w
        
        # Final classification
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