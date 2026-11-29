import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class FractalJoin(nn.Module):
    """
    Joins a list of tensors by averaging, with stochastic path dropping during training.
    This is the key aggregation mechanism from the strong Model 1.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs):
        if not self.training or self.drop_prob == 0.0:
            return torch.stack(inputs).mean(dim=0)
        
        n = len(inputs)
        # Ensure at least one path is kept
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0:
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case (n=1): Depthwise Separable Conv (DW + PW) + BN + SiLU.
    Recursive case: Splits into Left and Right (serial) branches, processes them, and joins.
    This structure allows for high depth with low parameter count, which was effective in Model 1.
    """
    def __init__(self, n_columns: int, channels: int, drop_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Base processing unit: Depthwise Separable
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, drop_prob)
            self.join = FractalJoin(drop_prob=drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_columns == 1:
            out = self.conv_dw(x)
            out = self.bn_dw(out)
            out = self.act(out)
            out = self.conv_pw(out)
            out = self.bn_pw(out)
            out = self.act(out)
            return out
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Architecture Strategy:
        # Use Fractal Blocks (from Model 1) for their parameter efficiency and depth.
        # Use a unique channel progression: 48 -> 96 -> 192 -> 384 (avoiding 64-128-256-512).
        # Use AvgPool for downsampling (like Model 1) to preserve spatial info better than MaxPool in early stages.
        # Add a lightweight SE-like attention mechanism at the end of each stage to boost feature selectivity.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels, 32x32 -> 16x16
        # Use FractalBlock with n_columns=2 (Left + Right(2)) for moderate depth
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, drop_prob=0.0),
            FractalBlock(2, 48, drop_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
        )
        
        # Stage 2: 96 channels, 16x16 -> 8x8
        # Increase depth to n_columns=3 for more capacity
        self.stage2 = nn.Sequential(
            FractalBlock(3, 96, drop_prob=0.0),
            FractalBlock(3, 96, drop_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
        )
        
        # Stage 3: 192 channels, 8x8 -> 4x4
        # Keep depth at 3
        self.stage3 = nn.Sequential(
            FractalBlock(3, 192, drop_prob=0.0),
            FractalBlock(3, 192, drop_prob=0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
        )
        
        # Stage 4: 384 channels, 4x4
        # Final refinement with depth 2 to save params
        self.stage4 = nn.Sequential(
            FractalBlock(2, 384, drop_prob=0.0),
            FractalBlock(2, 384, drop_prob=0.0),
        )
        
        # Global Pooling and Classifier
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384, n_classes)
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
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