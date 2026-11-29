import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block."""
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1)
        y = y.view(b, c)
        y = F.relu(self.fc1(y), inplace=True)
        y = torch.sigmoid(self.fc2(y))
        y = y.view(b, c, 1, 1)
        return x * y

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block inspired by Model 1.
    Structure:
    If depth == 1:
        x -> DWConv(3x3) -> BN -> Act -> PWConv(1x1) -> BN -> Act -> SE -> x
    If depth > 1:
        x -> Split into Left (depth-1) and Right (depth-1)
        Join via Weighted Average (FractalDropPath-like logic but deterministic weights for stability in 1 epoch)
    """
    def __init__(self, depth, channels, drop_path_prob=0.0):
        super(FractalBlock, self).__init__()
        self.depth = depth
        self.channels = channels
        
        if self.depth == 1:
            # Base case: Efficient processing block
            self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
            self.bn1 = nn.BatchNorm2d(channels)
            self.act = nn.SiLU(inplace=True)
            self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            self.bn2 = nn.BatchNorm2d(channels)
            self.se = SEBlock(channels)
            self.drop_path = DropPath(drop_path_prob)
        else:
            # Recursive case
            self.left = FractalBlock(self.depth - 1, channels, drop_path_prob)
            self.right = FractalBlock(self.depth - 1, channels, drop_path_prob)
            # Learnable mixing weights for the join
            self.mix_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
            self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        if self.depth == 1:
            identity = x
            out = self.dw_conv(x)
            out = self.bn1(out)
            out = self.act(out)
            out = self.pw_conv(out)
            out = self.bn2(out)
            out = self.act(out)
            out = self.se(out)
            out = self.drop_path(out)
            return identity + out
        else:
            out_left = self.left(x)
            out_right = self.right(x)
            
            # Weighted combination
            w = torch.softmax(self.mix_weights, dim=0)
            out = w[0] * out_left + w[1] * out_right
            
            # Residual connection for the whole fractal block
            out = x + out
            return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 32
        # Stage 1: 32 -> 64 (Depth 2 Fractal Blocks)
        # Stage 2: 64 -> 128 (Depth 3 Fractal Blocks)
        # Stage 3: 128 -> 256 (Depth 4 Fractal Blocks)
        # Head: GAP -> FC
        
        # Channel progression: 32, 64, 128, 256
        # This is distinct from 48-96-192-384 (Model to improve) and 64-128-256-512 (Standard).
        # We use Fractal Blocks which are unique compared to standard ResNet/MBConv.
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64
        # Two Fractal Blocks of depth 2
        # Downsample at the end of the stage
        self.stage1 = nn.Sequential(
            FractalBlock(2, 32),
            FractalBlock(2, 32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 -> 128
        # Two Fractal Blocks of depth 3
        self.stage2 = nn.Sequential(
            FractalBlock(3, 64),
            FractalBlock(3, 64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 -> 256
        # Two Fractal Blocks of depth 4
        self.stage3 = nn.Sequential(
            FractalBlock(4, 128),
            FractalBlock(4, 128),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Final Refinement Stage (No downsample)
        self.head = nn.Sequential(
            FractalBlock(4, 256),
            FractalBlock(4, 256)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        # Initialize weights
        self._init_weights()
        self.to(device)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
            # Initialize mix_weights to 0.5, 0.5 (softmax will handle)
            if hasattr(m, 'mix_weights') and isinstance(m, FractalBlock):
                nn.init.constant_(m.mix_weights, 0.5)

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