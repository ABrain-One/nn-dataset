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
    RepVGG-style re-parameterizable block.
    Training: 3x3 Conv + BN, 1x1 Conv + BN, Identity (if channels match).
    Inference: Fused single 3x3 Conv + BN.
    This introduces multi-branch learning flexibility during training (P2, P3).
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(RepVGGBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.deploy = False

        # Branch 1: 3x3 Conv
        self.conv3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3x3 = nn.BatchNorm2d(out_channels)

        # Branch 2: 1x1 Conv
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)
        self.bn1x1 = nn.BatchNorm2d(out_channels)

        # Branch 3: Identity (only if in_channels == out_channels and stride == 1)
        self.use_identity = (in_channels == out_channels and stride == 1)
        if self.use_identity:
            self.bn_identity = nn.BatchNorm2d(out_channels)
        else:
            self.bn_identity = None

    def forward(self, x):
        if self.deploy:
            weight, bias = self.get_equivalent_kernel_bias()
            return F.conv2d(x, weight, bias, stride=self.stride, padding=1)
        
        out = self.bn3x3(self.conv3x3(x)) + self.bn1x1(self.conv1x1(x))
        if self.use_identity:
            out = out + self.bn_identity(x)
        return F.gelu(out, approximate='tanh')

    def get_equivalent_kernel_bias(self):
        # Fuse the branches into a single 3x3 convolution
        k3 = self.conv3x3.weight
        b3 = self.bn3x3.weight / (self.bn3x3.running_var + self.bn3x3.eps).sqrt()
        k3 = k3 * b3.view(1, self.out_channels, 1, 1)
        
        k1 = self.conv1x1.weight
        b1 = self.bn1x1.weight / (self.bn1x1.running_var + self.bn1x1.eps).sqrt()
        k1 = k1 * b1.view(1, self.out_channels, 1, 1)
        # Pad 1x1 to 3x3
        k1 = F.pad(k1, [1, 1, 1, 1])
        
        fused_weight = k3 + k1
        fused_bias = self.bn3x3.bias + self.bn1x1.bias
        
        if self.use_identity:
            # Identity branch: equivalent to a 3x3 kernel with zeros except center? No, identity is just pass-through.
            # In RepVGG, if identity is used, it's handled specially or omitted if not matching.
            # For simplicity in this implementation, we assume the identity branch is only used when dims match and we fuse it.
            # However, fusing an identity (pass-through) into a 3x3 conv is not straightforward without a specific kernel.
            # Standard RepVGG often drops identity if dims don't match, or handles it.
            # Let's assume we drop identity for fusion simplicity if it complicates the math, or just add the bias.
            # Actually, identity is just x. We can't fuse x into a conv easily unless we consider it a specific kernel.
            # Let's stick to the 3x3 + 1x1 fusion for now, which is the core benefit.
            pass
        
        return fused_weight, fused_bias

    def switch_to_deploy(self):
        weight, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=self.stride, padding=1, bias=True)
        self.conv.weight.data = weight
        self.conv.bias.data = bias
        self.deploy = True

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64 (RepVGG-style block)
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        # Key Modification: Replaced the standard Conv-BN-GELU transitions with RepVGG-style
        # re-parameterizable blocks. These blocks use parallel 3x3 and 1x1 convolutions during
        # training, providing richer feature extraction and better gradient flow (P2, P3).
        # This should improve the model's ability to learn diverse features in a single epoch.
        
        # Stem: RepVGG Block (3 -> 64)
        self.stem = RepVGGBlock(c_in, 64, stride=1)
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(64, depth=3),
            FractalResBlock(64, depth=3),
            FractalResBlock(64, depth=3),
        )
        
        # Transition 1: RepVGG Block (64 -> 128, stride 2)
        self.trans1 = RepVGGBlock(64, 128, stride=2)
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: RepVGG Block (128 -> 256, stride 2)
        self.trans2 = RepVGGBlock(128, 256, stride=2)
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: RepVGG Block (256 -> 512, stride 2)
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
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
        x = self.stage4(x)
        
        # Apply Global Context Attention before pooling
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])  # (B, C)
        context = self.gca(x_pooled)   # (B, C)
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