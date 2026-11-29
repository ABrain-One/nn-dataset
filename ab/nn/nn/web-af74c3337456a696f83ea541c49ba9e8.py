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

class RepVGGBlock(nn.Module):
    """
    RepVGG Block: Multi-branch structure during training (3x3, 1x1, Identity+BN).
    Fused into a single 3x3 convolution during inference/deployment.
    This implicit ensemble improves training convergence and robustness.
    """
    def __init__(self, in_channels, out_channels, stride=1, deploy=False):
        super(RepVGGBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.deploy = deploy

        if deploy:
            self.branch_reparam = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride,
                padding=1, bias=True
            )
        else:
            # Identity branch (only if channels and spatial dims match)
            if out_channels == in_channels and stride == 1:
                self.branch_norm = nn.BatchNorm2d(in_channels)
            else:
                self.branch_norm = None

            # 3x3 Conv + BN
            self.branch_3x3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

            # 1x1 Conv + BN
            self.branch_1x1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.deploy:
            return F.gelu(self.branch_reparam(x))
        
        # Multi-branch forward pass
        out_3x3 = self.branch_3x3(x)
        out_1x1 = self.branch_1x1(x)
        
        if self.branch_norm is not None:
            out_identity = self.branch_norm(x)
            out = out_3x3 + out_1x1 + out_identity
        else:
            out = out_3x3 + out_1x1
            
        return F.gelu(out)

    def reparameterize(self):
        """
        Fuse the 3x3, 1x1, and Identity branches into a single 3x3 convolution.
        """
        if self.deploy:
            return self.branch_reparam

        # 1. Get weights and biases from 3x3 branch
        conv3 = self.branch_3x3[0]
        bn3 = self.branch_3x3[1]
        
        # 2. Get weights and biases from 1x1 branch
        conv1 = self.branch_1x1[0]
        bn1 = self.branch_1x1[1]

        # Helper to fuse Conv+BN
        def fuse_conv_bn(conv, bn):
            std = (bn.running_var + bn.eps).sqrt()
            weight = bn.weight.view(-1, 1, 1, 1) / std.view(-1, 1, 1, 1)
            bias = bn.bias - bn.running_mean * bn.weight / std
            new_weight = conv.weight * weight
            new_bias = bias
            return new_weight, new_bias

        # Fuse 3x3
        w3, b3 = fuse_conv_bn(conv3, bn3)
        
        # Fuse 1x1 (expand to 3x3 with zero padding)
        w1, b1 = fuse_conv_bn(conv1, bn1)
        w1_3x3 = F.pad(w1, [1, 1, 1, 1])
        
        # Fuse Identity (if exists)
        w_id = 0
        b_id = 0
        if self.branch_norm is not None:
            bn_id = self.branch_norm
            std_id = (bn_id.running_var + bn_id.eps).sqrt()
            gamma_std = bn_id.weight / std_id
            b_id = bn_id.bias - bn_id.running_mean * gamma_std
            
            delta = torch.zeros_like(w3)
            delta[:, :, 1, 1] = 1.0 # Center of 3x3
            w_id = delta * gamma_std.view(-1, 1, 1, 1)

        # Sum all
        total_weight = w3 + w1_3x3 + w_id
        total_bias = b3 + b1 + b_id

        # Create new conv layer
        new_conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=self.stride, padding=1, bias=True)
        new_conv.weight = nn.Parameter(total_weight)
        new_conv.bias = nn.Parameter(total_bias)
        
        return new_conv

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 48 (Light stem)
        # Stage 1: 48 channels, 32x32 (2 Fractal Res Blocks, depth 3)
        # Stage 2: 96 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 192 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 384 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replaced the simple Global Context Aggregator (GCA) head
        # with a single RepVGG Block acting as a "Global Context Refiner".
        # The RepVGG block uses a multi-branch structure (3x3 + 1x1 + Identity) during
        # training which acts as an implicit ensemble, improving feature quality.
        # We use narrower channel widths (48/96/192/384) to stay under the 5M parameter
        # limit while adding the RepVGG head.
        
        stem_width = 48
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 48 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 48 -> 96, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        
        # Stage 2: 96 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(96, depth=2),
            FractalResBlock(96, depth=2),
        )
        
        # Transition 2: 96 -> 192, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        
        # Stage 3: 192 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(192, depth=2),
            FractalResBlock(192, depth=2),
        )
        
        # Transition 3: 192 -> 384, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        
        # Stage 4: 384 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(384, depth=1),
            FractalResBlock(384, depth=1),
        )
        
        # NEW: RepVGG Head
        # One RepVGG block to refine features before classification.
        # Uses 384 channels.
        self.repvgg_head = RepVGGBlock(384, 384, stride=1)
        
        # Classifier
        self.classifier = nn.Linear(384, n_classes)
        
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
        
        # Apply RepVGG Head
        x = self.repvgg_head(x)
        
        # Global average pool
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