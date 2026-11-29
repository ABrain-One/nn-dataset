import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GhostModule(nn.Module):
    """
    Generates additional feature maps using cheap linear operations (1x1 convs)
    to expand the feature space without heavy computation, inspired by GhostNet.
    """
    def __init__(self, in_channels, out_channels, scale=2, device=None):
        super(GhostModule, self).__init__()
        self.scale = scale
        self.out_channels = out_channels
        self.ghost_channels = out_channels // scale
        
        # Primary feature maps
        self.primary = nn.Sequential(
            nn.Conv2d(in_channels, self.ghost_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.ghost_channels),
            nn.SiLU(inplace=True)
        )
        
        # Cheap linear operations to generate ghost feature maps
        self.ghost = nn.Conv2d(self.ghost_channels, out_channels - self.ghost_channels, kernel_size=1, bias=False)

    def forward(self, x):
        # Generate primary feature maps
        x = self.primary(x)
        
        # Generate ghost feature maps
        ghost = self.ghost(x)
        
        # Concatenate
        out = torch.cat([x, ghost], dim=1)
        return out

class HNetBlock(nn.Module):
    """
    A hybrid block combining depthwise convolution, attention, and ghost expansion.
    Structure:
    1. Depthwise Conv (3x3) + BN + SiLU
    2. Pointwise Conv (1x1) + BN
    3. SE Attention (Squeeze-Excitation)
    4. Ghost Expansion (1x1 convs to expand channels)
    5. Residual Connection (with channel projection if needed)
    """
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=2, se_reduction=4):
        super(HNetBlock, self).__init__()
        self.needs_proj = (in_channels != out_channels) or (stride != 1)
        
        # 1. Depthwise Conv
        self.dw_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=stride, groups=in_channels, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_channels)
        
        # 2. Pointwise Conv (to adjust channels to intermediate)
        mid_channels = in_channels * 2
        self.pw_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(mid_channels)
        
        # 3. SE Attention
        se_mid = max(1, mid_channels // se_reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(mid_channels, se_mid),
            nn.SiLU(inplace=True),
            nn.Linear(se_mid, mid_channels),
            nn.Sigmoid()
        )
        
        # 4. Ghost Module to expand to out_channels
        # Ghost module takes mid_channels and produces out_channels
        # Note: GhostModule assumes out_channels is divisible by scale. 
        # We set scale=2, so out_channels must be even. 
        # If out_channels is not even, we adjust.
        # Let's force out_channels to be even by adding 1 if needed in the caller, 
        # or just make the ghost module flexible.
        # For simplicity, let's assume out_channels is divisible by 2. 
        # If not, we can just use a standard 1x1 conv for the last part.
        # Let's make GhostModule flexible: if out_channels % scale != 0, just use 1x1.
        
        # Actually, let's simplify: 
        # Primary: mid_channels -> mid_channels // 2
        # Ghost: mid_channels // 2 -> out_channels - mid_channels // 2
        # This is getting complex. Let's use a simpler "Ghost-like" expansion:
        # Split output channels into two halves. First half is 1x1 conv, second half is 3x3 depthwise + 1x1?
        # No, let's stick to the standard GhostNet idea but adapted.
        
        # Let's just use a standard 1x1 conv for the final projection if we don't want complexity.
        # But the prompt asks for unique blocks.
        
        # Let's refine the block:
        # Input C_in
        # DW 3x3 -> C_in
        # PW 1x1 -> 2 * C_in (Expansion)
        # SE on 2 * C_in
        # PW 1x1 -> C_out (Projection)
        # This is a standard Inverted Residual. 
        # To make it unique, let's add a "Multi-scale" branch.
        
        # Revised HNetBlock:
        # Branch 1: DW 3x3 -> PW 1x1 (Identity-like path)
        # Branch 2: DW 5x5 -> PW 1x1 (Wide path)
        # Sum + SE + BN
        
        # Let's implement this "Dual-Scale" block.
        
        # Re-initializing attributes for Dual-Scale
        # We need to clear the previous ones or define them properly.
        # Since I'm rewriting the class, I'll define it fresh.
        
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=stride, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, stride=stride, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        # SE on the summed output
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, max(1, out_channels // 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(1, out_channels // 4), out_channels),
            nn.Sigmoid()
        )
        
        self.act = nn.SiLU(inplace=True)
        
        # Shortcut
        if self.needs_proj:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        id_x = self.shortcut(x)
        
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        
        out = b1 + b2
        
        # SE
        se_out = self.se(out)
        # se_out shape is (B, out_channels)
        # out shape is (B, out_channels, H, W)
        # We need to reshape se_out to broadcast correctly
        se_out = se_out.view(se_out.size(0), se_out.size(1), 1, 1)
        out = out * se_out
        
        out = self.act(out)
        
        out = out + id_x
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 40
        # Stage 1: 40 channels, 32x32, 3 blocks
        # Stage 2: 80 channels, 16x16, 4 blocks
        # Stage 3: 160 channels, 8x8, 4 blocks
        # Stage 4: 320 channels, 4x4, 2 blocks
        # Head: GAP -> FC
        
        # This uses 40-80-160-320 progression.
        # Blocks are Dual-Scale (3x3 + 5x5 depthwise) with SE.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels, 32x32
        self.stage1 = nn.Sequential(
            HNetBlock(40, 40, stride=1),
            HNetBlock(40, 40, stride=1),
            HNetBlock(40, 40, stride=1),
        )
        
        # Transition to Stage 2: 40 -> 80, stride 2
        self.trans1 = HNetBlock(40, 80, stride=2)
        
        # Stage 2: 80 channels, 16x16
        self.stage2 = nn.Sequential(
            HNetBlock(80, 80, stride=1),
            HNetBlock(80, 80, stride=1),
            HNetBlock(80, 80, stride=1),
            HNetBlock(80, 80, stride=1),
        )
        
        # Transition to Stage 3: 80 -> 160, stride 2
        self.trans2 = HNetBlock(80, 160, stride=2)
        
        # Stage 3: 160 channels, 8x8
        self.stage3 = nn.Sequential(
            HNetBlock(160, 160, stride=1),
            HNetBlock(160, 160, stride=1),
            HNetBlock(160, 160, stride=1),
            HNetBlock(160, 160, stride=1),
        )
        
        # Transition to Stage 4: 160 -> 320, stride 2
        self.trans3 = HNetBlock(160, 320, stride=2)
        
        # Stage 4: 320 channels, 4x4
        self.stage4 = nn.Sequential(
            HNetBlock(320, 320, stride=1),
            HNetBlock(320, 320, stride=1),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(320, n_classes)
        )
        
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