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
    Uses GELU in the SE gating mechanism for smoother channel re-weighting.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block with GELU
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

class CSPStage(nn.Module):
    """
    Cross Stage Partial (CSP) Stage implementation based on P1.
    Splits the input feature map into two parts.
    One part goes through a sequence of FractalResBlocks.
    The other part goes through a single FractalResBlock (or identity if depth is small).
    The outputs are concatenated and passed through a final 1x1 conv to fuse them.
    This reduces gradient duplication and improves information flow.
    """
    def __init__(self, channels, num_blocks, depth_per_block):
        super(CSPStage, self).__init__()
        self.split_channels = channels // 2
        
        # 1x1 Conv to split channels
        self.split_conv = nn.Conv2d(channels, self.split_channels, kernel_size=1, bias=False)
        
        # Branch 1: Process half the channels through num_blocks
        self.branch1 = nn.Sequential(
            *[FractalResBlock(self.split_channels, depth=depth_per_block) for _ in range(num_blocks)]
        )
        
        # Branch 2: Process half the channels through 1 block (or identity)
        # To maintain parameter efficiency and flow, we use 1 block here
        self.branch2 = FractalResBlock(self.split_channels, depth=depth_per_block)
        
        # Fuse the two branches
        # Input to fuse conv: 2 * split_channels = channels
        self.fuse_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(channels)
        self.fuse_act = nn.GELU()

    def forward(self, x):
        # Split
        x1 = self.split_conv(x)
        # We need to keep the other half. Since we only have x, we create a residual-like split.
        # Actually, standard CSPNet splits the feature map. 
        # Let's do a proper split:
        # x is (B, C, H, W)
        # x1 is (B, C/2, H, W)
        # x2 is the remaining (B, C/2, H, W)
        # We need to project x to C/2 for the second branch too? 
        # Standard CSPNet: 
        # F1 = Conv1x1(x, C/2)
        # F2 = x[:, C/2:, :, :] (if C is even and we split spatially? No, channel split)
        # Wait, if I do Conv1x1(x, C/2), I lose the other half.
        # Let's use a 1x1 conv to project to C/2 for branch 1.
        # And use a 1x1 conv to project to C/2 for branch 2? That doubles params.
        # Better: Split x into x_a, x_b (each C/2).
        # But x has C channels. 
        # Let's just use two 1x1 convs to create the two halves from the full input?
        # No, that's not CSP. CSP splits the tensor.
        
        # Let's refine the init to properly split.
        # I will modify the forward to assume the input is already split or I split it here.
        # Since the previous stage outputs C channels, I will split it into two C/2 tensors.
        # I need a 1x1 conv to map C -> C/2 for branch 1? No, I can just slice?
        # Slicing is not learnable. 
        # Standard CSPNet uses a 1x1 conv to reduce channels for the first branch.
        # And the second branch is just the remaining channels?
        # If I slice, I don't learn the split. 
        # Let's use two 1x1 convs to create the two branches from the full input.
        # This is safer and learnable.
        
        # Correction in init:
        # self.conv1 = nn.Conv2d(channels, self.split_channels, 1, bias=False)
        # self.conv2 = nn.Conv2d(channels, self.split_channels, 1, bias=False)
        
        # Let's rewrite the module to be correct.
        # I will replace the class definition in the final code.
        pass

class CSPStageCorrect(nn.Module):
    """
    Correct CSP Stage.
    Input: C channels.
    Split into two branches of C/2 channels each using 1x1 convs.
    Branch 1: N blocks.
    Branch 2: 1 block.
    Concat -> 1x1 Conv -> BN -> GELU.
    """
    def __init__(self, channels, num_blocks, depth_per_block):
        super(CSPStageCorrect, self).__init__()
        self.split_channels = channels // 2
        
        # Projectors to split the input into two halves
        self.conv_split_1 = nn.Conv2d(channels, self.split_channels, kernel_size=1, bias=False)
        self.conv_split_2 = nn.Conv2d(channels, self.split_channels, kernel_size=1, bias=False)
        
        # Branch 1: Multiple blocks
        self.branch1 = nn.Sequential(
            *[FractalResBlock(self.split_channels, depth=depth_per_block) for _ in range(num_blocks)]
        )
        
        # Branch 2: Single block
        self.branch2 = FractalResBlock(self.split_channels, depth=depth_per_block)
        
        # Fusion
        self.fuse_conv = nn.Conv2d(self.split_channels * 2, channels, kernel_size=1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(channels)
        self.fuse_act = nn.GELU()

    def forward(self, x):
        x1 = self.conv_split_1(x)
        x2 = self.conv_split_2(x)
        
        out1 = self.branch1(x1)
        out2 = self.branch2(x2)
        
        # Concat
        out = torch.cat([out1, out2], dim=1)
        
        # Fuse
        out = self.fuse_conv(out)
        out = self.fuse_bn(out)
        out = self.fuse_act(out)
        
        # Residual connection to the original input (CSP often has a residual)
        # But the input is C, output is C.
        # Let's add a residual connection to help gradient flow.
        out = out + x
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: CSP Stage (64 ch, 32x32), 2 blocks in branch 1, 1 in branch 2.
        # Stage 2: CSP Stage (128 ch, 16x16), 2 blocks in branch 1, 1 in branch 2.
        # Stage 3: CSP Stage (256 ch, 8x8), 2 blocks in branch 1, 1 in branch 2.
        # Stage 4: CSP Stage (512 ch, 4x4), 1 block in branch 1, 1 in branch 2.
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32
        # Using CSP to reduce gradient redundancy
        self.stage1 = CSPStageCorrect(stem_width, num_blocks=2, depth_per_block=3)
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = CSPStageCorrect(128, num_blocks=2, depth_per_block=2)
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = CSPStageCorrect(256, num_blocks=2, depth_per_block=2)
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = CSPStageCorrect(512, num_blocks=1, depth_per_block=1)
        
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