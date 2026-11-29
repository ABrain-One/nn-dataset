import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth."""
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
    Recursive Fractal Block inspired by Model 1.
    It splits the computation into left and right branches, 
    where the right branch is a deeper recursion.
    This creates a tree-like depth without excessive parameter count.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super(FractalBlock, self).__init__()
        self.depth = depth
        self.channels = channels
        
        # The core processing unit: Depthwise Separable Conv
        # DW Conv (3x3) -> BN -> SiLU -> PW Conv (1x1) -> BN
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        if depth > 1:
            self.left = FractalBlock(depth - 1, channels, drop_prob)
            self.right_1 = FractalBlock(depth - 1, channels, drop_prob)
            self.right_2 = FractalBlock(depth - 1, channels, drop_prob)
            self.join = DropPath(drop_prob)
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None
            self.join = None

    def forward(self, x):
        if self.depth == 1:
            return self.conv(x)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Combine: Average the two branches (FractalDropPath behavior)
        # We use a simple average here, but with DropPath applied to the result
        # to mimic the stochastic nature of the join.
        combined = (out_left + out_right) / 2.0
        return self.join(combined)

class ChannelMixBlock(nn.Module):
    """
    A block that mixes channels using a 1x1 conv and adds a residual.
    Used for downsampling or channel transitions.
    """
    def __init__(self, in_ch, out_ch, stride=1):
        super(ChannelMixBlock, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # We combine the Fractal depth of Model 1 with the efficient channel progression.
        # We avoid the 64-128-256-512 progression.
        # We use a progression: 3 -> 40 -> 80 -> 160 -> 320.
        # This is distinct from 48-96-192-384 (Design 1/Model to improve) 
        # and 32-64-128-256 (Design 2/3).
        
        # Stem: 3 -> 40
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 40, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 -> 80 (Downsample 2x)
        # We use a FractalBlock (depth 2) at 40 channels, then downsample to 80.
        # Then a FractalBlock (depth 2) at 80 channels.
        self.stage1 = nn.Sequential(
            FractalBlock(depth=2, channels=40, drop_prob=0.0),
            ChannelMixBlock(40, 80, stride=2),
            FractalBlock(depth=2, channels=80, drop_prob=0.0),
        )
        
        # Stage 2: 80 -> 160 (Downsample 2x)
        self.stage2 = nn.Sequential(
            FractalBlock(depth=2, channels=80, drop_prob=0.0),
            ChannelMixBlock(80, 160, stride=2),
            FractalBlock(depth=2, channels=160, drop_prob=0.0),
        )
        
        # Stage 3: 160 -> 320 (Downsample 2x)
        self.stage3 = nn.Sequential(
            FractalBlock(depth=2, channels=160, drop_prob=0.0),
            ChannelMixBlock(160, 320, stride=2),
            FractalBlock(depth=2, channels=320, drop_prob=0.0),
        )
        
        # Final Head: Refine features at 320 channels
        self.head = FractalBlock(depth=1, channels=320, drop_prob=0.0)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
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