import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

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

class GhostModule(nn.Module):
    """
    Ghost module from GhostNet (P1, P2).
    Generates cheap 'ghost' feature maps via linear transformations (depthwise conv)
    from a small set of intrinsic feature maps.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, ghost_multipliers=2):
        super().__init__()
        # Intrinsic features: C_in -> C_out // multiplier
        intrinsic_out = max(1, out_channels // ghost_multipliers)
        self.ghost_multipliers = ghost_multipliers
        
        # Standard convolution for intrinsic features
        self.conv_intrinsic = nn.Conv2d(
            in_channels, intrinsic_out, 
            kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn_intrinsic = nn.BatchNorm2d(intrinsic_out)
        
        # Ghost operation: cheap linear transformation (depthwise conv)
        # Input is intrinsic_out, output is out_channels
        # Using depthwise conv with groups=intrinsic_out
        # The kernel size for ghost is usually small (1x1 or 3x3)
        self.conv_ghost = nn.Conv2d(
            intrinsic_out, out_channels, 
            kernel_size=1, stride=1, padding=0, bias=False
        )
        self.bn_ghost = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # Generate intrinsic features
        x_intrinsic = self.conv_intrinsic(x)
        x_intrinsic = self.bn_intrinsic(x_intrinsic)
        
        # Generate ghost features from intrinsic
        x_ghost = self.conv_ghost(x_intrinsic)
        x_ghost = self.bn_ghost(x_ghost)
        
        # Concatenate intrinsic and ghost features
        # Wait, GhostNet usually outputs just the ghost features or concatenates?
        # Paper says: "generate more feature maps... based on intrinsic".
        # Implementation: Output is the concatenation of intrinsic and ghost?
        # Or just ghost? 
        # "The first part involves ordinary convolutions... Given the intrinsic... apply simple linear operations... to generate many ghost feature maps."
        # Usually the output is the ghost features which are the bulk of the channels.
        # If we want out_channels total, and intrinsic is 1/multiplier, ghost is (multiplier-1)/multiplier?
        # Let's stick to: Output = Concat(Intrinsic, Ghost) if that sums to out_channels.
        # My init: intrinsic_out = out_channels // multiplier.
        # Ghost conv output is out_channels. That's too many.
        # Correction: Ghost conv should output (multiplier - 1) * intrinsic_out channels?
        # Let's adjust init to be cleaner.
        
        # Re-implementing logic in __init__ properly below in the file structure, 
        # but for now this class definition is a draft. I will fix it in the final code block.
        pass

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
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

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        # Apply SE
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (Ghost Module)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # KEY CHANGE: Replace standard Conv stem with Ghost Module.
        # Rationale: GhostNet (P1) shows that generating redundant feature maps via
        # cheap linear operations (ghost modules) can maintain performance while
        # reducing cost. In a one-epoch setting, this might provide a richer
        # feature space for the subsequent fractal blocks to exploit without
        # the parameter overhead of a dense convolution.
        
        stem_width = 64
        
        # Ghost Stem
        # Input: 3, Output: 64
        # We split 64 into intrinsic (16) and ghost (48)
        intrinsic_channels = 16
        ghost_channels = 48
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, intrinsic_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(intrinsic_channels),
            nn.GELU(),
            nn.Conv2d(intrinsic_channels, ghost_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ghost_channels),
        )
        # Concat intrinsic and ghost to get 64
        # Wait, the stem above only outputs ghost_channels (48). 
        # I need to output 64 total.
        # Let's create a proper GhostStem class or adjust.
        # For simplicity and correctness, I will implement a small GhostStem module.
        
        self.stem = GhostStem(c_in, stem_width, multiplier=4)
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        # Global Context Aggregator (GCA)
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Linear(512, n_classes)
        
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
        
        # Apply Global Context Attention before pooling
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled)
        context = context.view(b, c, 1, 1)
        x = x * context
        
        x = x.mean(dim=[2, 3])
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

class GhostStem(nn.Module):
    """
    Ghost-based stem module.
    Generates intrinsic features via conv, then ghost features via 1x1 conv.
    Concatenates them to reach target width.
    """
    def __init__(self, in_channels, out_channels, multiplier=4):
        super().__init__()
        intrinsic_ch = max(1, out_channels // multiplier)
        ghost_ch = out_channels - intrinsic_ch
        
        self.conv_intrinsic = nn.Conv2d(in_channels, intrinsic_ch, kernel_size=3, padding=1, bias=False)
        self.bn_intrinsic = nn.BatchNorm2d(intrinsic_ch)
        self.act_intrinsic = nn.GELU()
        
        # Ghost operation: 1x1 conv to expand from intrinsic to ghost_ch
        # Note: GhostNet typically uses depthwise for ghost, but 1x1 is also a cheap linear op.
        # To be faithful to "cheap operations" and P1, depthwise is preferred if possible,
        # but 1x1 is standard for channel expansion in ghost variants if groups don't match.
        # Since intrinsic_ch != ghost_ch, we can't just depthwise.
        # We use a 1x1 conv for the ghost part.
        self.conv_ghost = nn.Conv2d(intrinsic_ch, ghost_ch, kernel_size=1, bias=False)
        self.bn_ghost = nn.BatchNorm2d(ghost_ch)

    def forward(self, x):
        x_intrinsic = self.conv_intrinsic(x)
        x_intrinsic = self.bn_intrinsic(x_intrinsic)
        x_intrinsic = self.act_intrinsic(x_intrinsic)
        
        x_ghost = self.conv_ghost(x_intrinsic)
        x_ghost = self.bn_ghost(x_ghost)
        
        # Concatenate
        out = torch.cat([x_intrinsic, x_ghost], dim=1)
        return out