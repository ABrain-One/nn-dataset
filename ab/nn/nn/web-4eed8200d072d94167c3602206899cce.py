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

class RepVGGBlock(nn.Module):
    """
    RepVGG Block: Multi-branch (3x3, 1x1, Identity) during training.
    Fuses into a single 3x3 conv during inference.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(RepVGGBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # Branch 1: 3x3 Conv + BN
        self.conv3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3x3 = nn.BatchNorm2d(out_channels)
        
        # Branch 2: 1x1 Conv + BN (Only if stride is 1 and channels match)
        self.use_identity = (stride == 1 and in_channels == out_channels)
        self.use_1x1 = (in_channels == out_channels)
        
        if self.use_1x1:
            self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn1x1 = nn.BatchNorm2d(out_channels)
        else:
            self.conv1x1 = None
            self.bn1x1 = None
            
        if self.use_identity:
            self.bn_identity = nn.BatchNorm2d(out_channels)
        else:
            self.bn_identity = None

    def fuse(self):
        """
        Fuse the multi-branch structure into a single 3x3 convolution.
        """
        if not hasattr(self, 'fused_conv') or self.fused_conv is None:
            fused_conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=self.stride, padding=1, bias=True)
            fused_conv.weight.data.zero_()
            fused_conv.bias.data.zero_()
            
            # Fuse 3x3
            if self.conv3x3 is not None:
                w3 = self.bn3x3.weight.data.view(self.out_channels, self.in_channels, 1, 1) / self.bn3x3.num_batches_tracked # Approximation, better to use running stats properly
                # Correct BN fusion: w = w * gamma / sqrt(var + eps)
                gamma = self.bn3x3.weight.data.view(self.out_channels, 1, 1, 1)
                beta = self.bn3x3.bias.data.view(self.out_channels, 1, 1, 1)
                mean = self.bn3x3.running_mean.view(self.out_channels, 1, 1, 1)
                var = self.bn3x3.running_var.view(self.out_channels, 1, 1, 1)
                eps = self.bn3x3.eps
                w3_fused = self.conv3x3.weight.data * gamma / torch.sqrt(var + eps)
                b3_fused = beta - mean * gamma / torch.sqrt(var + eps)
                
                fused_conv.weight.data += w3_fused
                fused_conv.bias.data += b3_fused

            # Fuse 1x1
            if self.conv1x1 is not None:
                gamma = self.bn1x1.weight.data.view(self.out_channels, 1, 1, 1)
                beta = self.bn1x1.bias.data.view(self.out_channels, 1, 1, 1)
                mean = self.bn1x1.running_mean.view(self.out_channels, 1, 1, 1)
                var = self.bn1x1.running_var.view(self.out_channels, 1, 1, 1)
                eps = self.bn1x1.eps
                w1 = self.conv1x1.weight.data * gamma / torch.sqrt(var + eps)
                b1 = beta - mean * gamma / torch.sqrt(var + eps)
                
                # Pad 1x1 to 3x3
                w1_padded = F.pad(w1, [1, 1, 1, 1])
                fused_conv.weight.data += w1_padded
                fused_conv.bias.data += b1

            # Fuse Identity
            if self.bn_identity is not None:
                gamma = self.bn_identity.weight.data.view(self.out_channels, 1, 1, 1)
                beta = self.bn_identity.bias.data.view(self.out_channels, 1, 1, 1)
                mean = self.bn_identity.running_mean.view(self.out_channels, 1, 1, 1)
                var = self.bn_identity.running_var.view(self.out_channels, 1, 1, 1)
                eps = self.bn_identity.eps
                
                # Identity kernel is delta at center
                w_id = torch.zeros(self.out_channels, self.in_channels, 3, 3, device=self.conv3x3.weight.device, dtype=self.conv3x3.weight.dtype)
                for i in range(self.out_channels):
                    for j in range(self.in_channels):
                        if i == j:
                            w_id[i, j, 1, 1] = 1.0
                
                w_id_fused = w_id * gamma / torch.sqrt(var + eps)
                b_id_fused = beta - mean * gamma / torch.sqrt(var + eps)
                
                fused_conv.weight.data += w_id_fused
                fused_conv.bias.data += b_id_fused

            self.fused_conv = fused_conv
            # Remove original layers to save memory
            del self.conv3x3
            del self.bn3x3
            if self.conv1x1 is not None:
                del self.conv1x1
                del self.bn1x1
            if self.bn_identity is not None:
                del self.bn_identity

    def forward(self, x):
        if hasattr(self, 'fused_conv') and self.fused_conv is not None:
            return F.relu(self.fused_conv(x))

        out = self.bn3x3(self.conv3x3(x))
        
        if self.conv1x1 is not None:
            out += self.bn1x1(self.conv1x1(x))
        
        if self.bn_identity is not None:
            out += self.bn_identity(x)
            
        return F.relu(out)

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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (RepVGG Block)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replace the simple Conv+BN+GELU stem with a RepVGG Block.
        # Rationale: RepVGG's multi-branch training (3x3, 1x1, identity) acts as an implicit ensemble,
        # providing richer initial feature extraction and better gradient flow in the first layers.
        # This is particularly beneficial for one-epoch training where fast convergence of early layers
        # is critical. The fusion capability ensures no inference penalty if needed, though we train with branches.
        
        stem_width = 64
        
        # Use RepVGGBlock for the stem (3 -> 64, stride 1)
        # Note: RepVGGBlock assumes in_ch == out_ch for 1x1/identity branches.
        # Here 3 != 64, so it will effectively be just 3x3+BN+ReLU.
        # To make it more effective, we can use a standard Conv for the stem width change,
        # but the prompt asks for substantial changes based on RepVGG.
        # Let's use RepVGGBlock for the *first stage* blocks instead, or adapt the stem.
        # Actually, RepVGG blocks are best when in_ch == out_ch.
        # Let's insert RepVGG blocks into the stages where channels are constant.
        
        # Revised Strategy:
        # Keep Stem as Conv+BN+GELU (3->64).
        # Replace the *first* FractalResBlock in Stage 1 with a RepVGGBlock? No, FractalResBlock is the core.
        # Let's add a "RepVGG Pre-Block" or simply use RepVGGBlocks as the backbone *instead* of FractalResBlocks in some stages?
        # The prompt says "improve the best... model". The model is Fractal-based.
        # Let's integrate RepVGG blocks as *additional* parallel branches in the FractalResBlock, or replace the leaf?
        
        # Better Idea: Use RepVGG Blocks for the *Transitions* and *Stem* to ensure robust downsampling,
        # and keep FractalResBlocks for the main stages.
        # Or, replace the *Stem* with a sequence of RepVGG-like operations.
        
        # Let's try: Stem (Conv 3->64), then 2 RepVGG Blocks (64->64) before Stage 1.
        # This adds depth and multi-branch richness at the highest resolution.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Add 2 RepVGG Blocks at the start (32x32)
        self.repvgg_pre = nn.Sequential(
            RepVGGBlock(stem_width, stem_width, stride=1),
            RepVGGBlock(stem_width, stem_width, stride=1)
        )
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        # Use RepVGGBlock for transition? It handles stride.
        self.trans1 = RepVGGBlock(stem_width, 128, stride=2)
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = RepVGGBlock(128, 256, stride=2)
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = RepVGGBlock(256, 512, stride=2)
        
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
        x = self.repvgg_pre(x)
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