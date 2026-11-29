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

class SqueezeExcite(nn.Module):
    """Squeeze-Excite Block."""
    def __init__(self, in_ch, ratio=8):
        super(SqueezeExcite, self).__init__()
        hidden_dim = max(1, int(in_ch // ratio))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_ch, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, in_ch)
        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = y.view(b, c)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        y = y.view(b, c, 1, 1)
        return x * y

class FractalBlock(nn.Module):
    """
    Fractal Block inspired by Model 1.
    It creates a recursive structure (left, right1, right2) that is averaged.
    This provides multi-scale feature fusion within a single block depth.
    """
    def __init__(self, n_columns, channels, drop_prob=0.0, se_ratio=8):
        super(FractalBlock, self).__init__()
        self.n_columns = int(n_columns)
        self.channels = int(channels)
        
        # Core processing: Depthwise + Pointwise + BN + Act + SE
        # Using SiLU as in Model 1
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcite(channels, ratio=se_ratio)
        
        # Recursive sub-blocks
        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, drop_prob, se_ratio)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, drop_prob, se_ratio)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, drop_prob, se_ratio)
            # Simple average for joining, with optional drop path
            self.drop_path = DropPath(drop_prob)
        else:
            self.drop_path = nn.Identity()

    def forward(self, x):
        if self.n_columns == 1:
            out = self.dw_conv(x)
            out = self.bn1(out)
            out = self.act(out)
            out = self.pw_conv(out)
            out = self.bn2(out)
            out = self.se(out)
            return out
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Average the branches
        out = (out_left + out_right) / 2.0
        return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Combines the Fractal structure of Model 1 (strongest small model)
        # with a deeper, wider channel progression and Squeeze-Excite gating.
        # 
        # Channel progression: 48 -> 96 -> 192 -> 384
        #
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (with FractalBlocks)
        # Stage 2: 96 -> 192 (with FractalBlocks)
        # Stage 3: 192 -> 384 (with FractalBlocks)
        # Head: GAP -> FC
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        # 2 Fractal blocks at 48, then downsample to 96, then 2 Fractal blocks at 96
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, drop_prob=0.0),
            FractalBlock(2, 48, drop_prob=0.0),
            nn.Conv2d(48, 96, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(96),
            FractalBlock(2, 96, drop_prob=0.0),
            FractalBlock(2, 96, drop_prob=0.0),
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            FractalBlock(2, 96, drop_prob=0.0),
            FractalBlock(2, 96, drop_prob=0.0),
            nn.Conv2d(96, 192, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(192),
            FractalBlock(2, 192, drop_prob=0.0),
            FractalBlock(2, 192, drop_prob=0.0),
        )
        
        # Stage 3: 192 -> 384
        self.stage3 = nn.Sequential(
            FractalBlock(2, 192, drop_prob=0.0),
            FractalBlock(2, 192, drop_prob=0.0),
            nn.Conv2d(192, 384, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(384),
            FractalBlock(2, 384, drop_prob=0.0),
            FractalBlock(2, 384, drop_prob=0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        # Weight initialization
        self._initialize_weights()
        self.to(device)

    def _initialize_weights(self):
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

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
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