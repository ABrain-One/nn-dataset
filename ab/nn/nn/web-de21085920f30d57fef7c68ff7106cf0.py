import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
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

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block (from Model 1)
    Base case: Depthwise Conv -> BN -> SiLU -> Pointwise Conv -> BN
    Recursive case: Splits into Left and Right (sequential) branches, 
    averages them (DropPath), and then applies a final depthwise-separable block.
    """
    def __init__(self, depth, channels, drop_prob=0.0):
        super(FractalBlock, self).__init__()
        self.depth = depth
        self.channels = channels
        
        # The "leaf" processing unit: DW Conv -> BN -> SiLU -> PW Conv -> BN
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        if depth > 1:
            # Recursively build the branches
            # Model 1 used: left (depth-1), right_1 (depth-1), right_2 (depth-1)
            # We will mimic this structure for fidelity to the strong model.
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
        if self.depth > 1:
            out_left = self.left(x)
            out_right = self.right_2(self.right_1(x))
            out = self.join([out_left, out_right])
        else:
            out = x
            
        # Apply the leaf processing
        out = self.dw_conv(out)
        out = self.bn1(out)
        out = self.act(out)
        out = self.pw_conv(out)
        out = self.bn2(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Combines the Fractal Recursion (Model 1) with SE Attention (Design 1) 
        # and a unique channel progression (48, 96, 192, 384) to avoid standard layouts.
        # We use Depth 2 for early stages (efficiency) and Depth 3 for later stages (expressivity).
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 channels
        # Use Fractal Depth 2
        self.stage1 = nn.Sequential(
            FractalBlock(depth=2, channels=48),
            FractalBlock(depth=2, channels=48),
            nn.AvgPool2d(2),
        )
        
        # Transition 48 -> 96
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96 channels
        # Use Fractal Depth 2
        self.stage2 = nn.Sequential(
            FractalBlock(depth=2, channels=96),
            FractalBlock(depth=2, channels=96),
            nn.AvgPool2d(2),
        )
        
        # Transition 96 -> 192
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192 channels
        # Use Fractal Depth 3 (higher expressivity for smaller feature maps)
        self.stage3 = nn.Sequential(
            FractalBlock(depth=3, channels=192),
            FractalBlock(depth=3, channels=192),
            nn.AvgPool2d(2),
        )
        
        # Transition 192 -> 384
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384 channels
        # Use Fractal Depth 2 (final stage, keep it efficient but deep)
        self.stage4 = nn.Sequential(
            FractalBlock(depth=2, channels=384),
            FractalBlock(depth=2, channels=384),
        )
        
        # SE Block on the final features before pooling
        self.se = SEBlock(384, reduction=8)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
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
        
        x = self.se(x)
        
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