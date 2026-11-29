import torch
import torch.nn as nn
import torch.nn.functional as F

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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block from Model 1.
    This structure provides high effective depth and complex feature interactions
    with a relatively low parameter count (depthwise-separable core).
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super(FractalBlock, self).__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Core: Depthwise 3x3 -> Pointwise 1x1 -> BN -> SiLU
        # This is efficient and preserves spatial info well.
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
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
    """
    Joins multiple branches by averaging them, with stochastic depth applied
    to the list of branches.
    """
    def __init__(self, drop_prob: float = 0.0):
        super(FractalDropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs):
        if not self.training:
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        # Mask for branches
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class DualStreamBlock(nn.Module):
    """
    A hybrid block that combines a wide "Inverted" path (MobileNet-style)
    and a deep "Fractal" path (Model 1-style).
    
    The Inverted path provides fast feature expansion and spatial mixing.
    The Fractal path provides deep, recursive feature refinement.
    They are fused via channel concatenation and projection.
    """
    def __init__(self, in_ch, out_ch, stride=1, fractal_depth=2, expand_ratio=4):
        super(DualStreamBlock, self).__init__()
        self.use_shortcut = (stride == 1 and in_ch == out_ch)
        
        # Path 1: Inverted Residual (MobileNetV3-like)
        # Expand -> Depthwise -> Project
        mid_ch = int(in_ch * expand_ratio)
        self.inverted_path = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        # Path 2: Fractal Block (Recursive)
        # We run the fractal block on the input, but we need to handle stride.
        # If stride > 1, we apply stride to the first layer of the fractal block?
        # Simpler: Apply stride in the Inverted path, and use AvgPool for Fractal path if needed?
        # Actually, FractalBlock preserves spatial dims. If stride=2, we need to downsample.
        # Let's make FractalBlock operate on the same spatial resolution as the input to the block.
        # If stride=2, the Inverted path outputs H/2. The Fractal path outputs H.
        # We must downsample the Fractal path output to match.
        
        # To keep it simple and efficient:
        # If stride == 1: Fractal input is x, output is x_res.
        # If stride == 2: Fractal input is x, output is x_res (HxW). We need to pool it to H/2xW/2.
        
        self.fractal_block = FractalBlock(fractal_depth, in_ch, 0.0)
        self.fractal_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        
        # If stride > 1, we need to downsample the fractal branch output
        if stride > 1:
            self.fractal_pool = nn.AvgPool2d(stride)
        else:
            self.fractal_pool = nn.Identity()
            
        self.fractal_bn = nn.BatchNorm2d(out_ch)
        self.fractal_act = nn.SiLU(inplace=True)
        
        # Fusion: Concatenate [Inverted_Out, Fractal_Out] -> Conv 1x1
        # Input channels to fusion: out_ch (from inverted) + out_ch (from fractal) = 2 * out_ch
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True)
        )
        
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        # Inverted Path
        inv_out = self.inverted_path(x)
        
        # Fractal Path
        frac_out = self.fractal_block(x)
        frac_out = self.fractal_pool(frac_out)
        frac_out = self.fractal_proj(frac_out)
        frac_out = self.fractal_bn(frac_out)
        frac_out = self.fractal_act(frac_out)
        
        # Fuse
        fused = torch.cat([inv_out, frac_out], dim=1)
        out = self.fusion(fused)
        
        out = self.drop_path(out)
        
        if self.use_shortcut:
            out = out + x
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel Progression: 32 -> 64 -> 128 -> 256
        # Avoids 64-128-256-512 and 48-96-192-384.
        
        # Stem: 3 -> 32
        # Use a standard conv to establish features
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64 (Downsample x2)
        # 1 DualStreamBlock with stride 2
        self.stage1 = nn.Sequential(
            DualStreamBlock(32, 64, stride=2, fractal_depth=2, expand_ratio=4),
            DualStreamBlock(64, 64, stride=1, fractal_depth=2, expand_ratio=4),
        )
        
        # Stage 2: 64 -> 128 (Downsample x2)
        # 2 DualStreamBlocks: one stride 1, one stride 2
        self.stage2 = nn.Sequential(
            DualStreamBlock(64, 64, stride=1, fractal_depth=2, expand_ratio=4),
            DualStreamBlock(64, 128, stride=2, fractal_depth=2, expand_ratio=4),
            DualStreamBlock(128, 128, stride=1, fractal_depth=2, expand_ratio=4),
        )
        
        # Stage 3: 128 -> 256 (Downsample x2)
        # 2 DualStreamBlocks: one stride 1, one stride 2
        self.stage3 = nn.Sequential(
            DualStreamBlock(128, 128, stride=1, fractal_depth=2, expand_ratio=4),
            DualStreamBlock(128, 256, stride=2, fractal_depth=2, expand_ratio=4),
            DualStreamBlock(256, 256, stride=1, fractal_depth=2, expand_ratio=4),
        )
        
        # Final refinement block
        self.head = DualStreamBlock(256, 256, stride=1, fractal_depth=2, expand_ratio=4)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        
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