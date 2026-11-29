import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

# --- MANDATORY FOR EVAL ENGINE ---
def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Helper Classes ---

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

class FractalBlock(nn.Module):
    """
    Recursive depthwise-separable block from Model 1.
    This structure creates deep, narrow paths which are efficient and capture hierarchical features well.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float = 0.0):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        activation_layer = nn.SiLU(inplace=True)
        # Depthwise + Pointwise (EfficientNet style)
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

class ChannelMixingBlock(nn.Module):
    """
    A lightweight mixer block inspired by the gating in the model to improve, but simplified for stability.
    It uses a 1x1 conv to mix channels, followed by a depthwise 3x3 conv for spatial mixing.
    This provides a different inductive bias than standard convs.
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.act1 = nn.GELU()
        
        # 1x1 Channel Mixing
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        
        self.norm2 = nn.BatchNorm2d(channels)
        self.act2 = nn.GELU()
        
        # 3x3 Depthwise Spatial Mixing
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        
        self.drop_path = DropPath(drop_path_prob)
        
    def forward(self, x):
        identity = x
        
        # Path 1: Channel Mixing
        y = self.norm1(x)
        y = self.act1(y)
        y = self.conv_pw(y)
        
        # Path 2: Spatial Mixing
        y = self.norm2(y)
        y = self.act2(y)
        y = self.conv_dw(y)
        
        y = self.drop_path(y)
        return identity + y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input size is expected to be 32x32 for CIFAR
        # We derive spatial dims if needed, but standard CIFAR is 32x32
        
        # Architecture Strategy:
        # 1. Stem: Standard 3x3 conv to establish basic features.
        # 2. Stage 1: Fractal Blocks (from Model 1) for deep, efficient feature extraction.
        # 3. Stage 2: Channel Mixing Blocks (new design) for robust channel interaction.
        # 4. Stage 3: Fractal Blocks again, but deeper, to refine features.
        # 5. Head: GAP + FC.
        
        # Channel progression: 48 -> 96 -> 192 -> 384 (avoiding 64-128-256-512)
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, spatial 32x32
        # Use FractalBlock with n_columns=2 for depth without excessive params
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, 0.0),
            FractalBlock(2, 48, 0.0),
        )
        
        # Transition 1: Downsample 32->16, 48->96
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels, spatial 16x16
        # Use ChannelMixingBlock for variety and stability
        self.stage2 = nn.Sequential(
            ChannelMixingBlock(96, drop_path_prob=0.0),
            ChannelMixingBlock(96, drop_path_prob=0.0),
        )
        
        # Transition 2: Downsample 16->8, 96->192
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels, spatial 8x8
        # Use FractalBlock with n_columns=3 for deeper refinement
        self.stage3 = nn.Sequential(
            FractalBlock(3, 192, 0.0),
            FractalBlock(3, 192, 0.0),
        )
        
        # Transition 3: Downsample 8->4, 192->384
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels, spatial 4x4
        # Final refinement with ChannelMixing
        self.stage4 = nn.Sequential(
            ChannelMixingBlock(384, drop_path_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier with a small hidden layer for better generalization
        self.classifier = nn.Sequential(
            nn.Linear(384, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(512, n_classes)
        )
        
        self.to(device)
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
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