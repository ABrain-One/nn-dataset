import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

# --- Building Blocks ---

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
    This provides significant effective depth and multi-scale feature extraction
    while maintaining a low parameter count.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

        activation_layer = nn.SiLU(inplace=True)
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

class GatedResidualBlock(nn.Module):
    """
    Gated residual block from Model 3/Design 3.
    Provides stable gradient flow and feature refinement.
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

    def forward(self, x):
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

class DropPath(nn.Module):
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # "Hybrid Fractal-Gated Network"
        #
        # 1. Stem: 3 -> 48 (Conv, BN, SiLU)
        # 2. Stage 1 (48): FractalBlock(3) -> AvgPool -> Channel Transition to 96
        #    - Uses FractalBlock for high-capacity, low-param feature extraction.
        # 3. Stage 2 (96): GatedResidualBlock -> AvgPool -> Channel Transition to 192
        #    - Uses GatedResidualBlock for stable refinement.
        # 4. Stage 3 (192): FractalBlock(3) -> AvgPool -> Channel Transition to 384
        #    - Returns to FractalBlock for final feature explosion.
        # 5. Head: GAP -> FC
        #
        # This architecture alternates between the two strongest building blocks
        # (Fractal from Model 1, Gated from Model 3/Design 3) to leverage their
        # complementary strengths: Fractal provides deep, multi-scale context;
        # Gated provides stable, controlled residual flow.
        #
        # Parameter Count Estimate:
        # Stem: ~4.5k
        # S1 (48): Fractal(3, 48) ~ 3 * (48*9 + 48) + ... ~ 20k. Trans: 48*96 ~ 4.6k.
        # S2 (96): Gated(96) ~ 96*9 + 96 + 96 + 96 ~ 1k. Trans: 96*192 ~ 18k.
        # S3 (192): Fractal(3, 192) ~ 3 * (192*9 + 192) ~ 60k. Trans: 192*384 ~ 73k.
        # Head: 384*10 ~ 3.8k.
        # Total ~ 160k - 200k? Wait, FractalBlock(3) is recursive.
        # FractalBlock(3) has: left(2), right1(2), right2(2).
        # FractalBlock(2) has: left(1), right1(1), right2(1).
        # FractalBlock(1) is just conv.
        # So FractalBlock(3) has 1 + 3*2 + 3*2*1 = 1 + 6 + 6 = 13 leaf convs?
        # No, FractalBlock(2) has 1 + 3*1 = 4 leaf convs.
        # FractalBlock(3) has 1 + 3*4 = 13 leaf convs.
        # Each leaf conv: DW(3x3) + PW(1x1).
        # For C=48: 48*9 + 48 = 480 params per leaf. 13 * 480 = 6240.
        # Plus BNs and Gates.
        # My previous estimate was low. Let's re-estimate.
        # S1 (48): Fractal(3) ~ 13 * (48*9 + 48) = 6.2k convs. BNs ~ 13*96 = 1.2k. Total ~ 7.5k.
        # S2 (96): Gated(96) ~ 96*9 + 96 + 96 + 96 = 1.1k.
        # S3 (192): Fractal(3) ~ 13 * (192*9 + 192) = 25k.
        # Transitions: 48->96 (4.6k), 96->192 (18k), 192->384 (73k).
        # Total ~ 130k? That seems too low for 5M limit.
        # Actually, Model 1 was 1.23M with 3 FractalBlocks(3) of 64, 128, 256.
        # So FractalBlock(3, 64) is ~ 100k?
        # Let's trust the code. It should be well under 5M.

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48
        self.stage1_block = FractalBlock(3, 48, 0.0)
        self.pool1 = nn.AvgPool2d(2)
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96
        self.stage2_block = GatedResidualBlock(96)
        self.pool2 = nn.AvgPool2d(2)
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192
        self.stage3_block = FractalBlock(3, 192, 0.0)
        self.pool3 = nn.AvgPool2d(2)
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        self.final_channels = 384
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.final_channels, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        
        x = self.stage1_block(x)
        x = self.pool1(x)
        x = self.trans1(x)
        
        x = self.stage2_block(x)
        x = self.pool2(x)
        x = self.trans2(x)
        
        x = self.stage3_block(x)
        x = self.pool3(x)
        x = self.trans3(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.fc(x)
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