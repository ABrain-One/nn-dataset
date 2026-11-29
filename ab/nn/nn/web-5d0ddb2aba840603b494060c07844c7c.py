import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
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
    """Squeeze and Excitation block with GELU activation for smoothness."""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        hidden_dim = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class MBConvBlock(nn.Module):
    """
    MobileNetV3-style block with Inverted Bottleneck.
    Includes SE block, SiLU activation, and optional drop path.
    """
    def __init__(self, in_channels, out_channels, stride=1, use_se=True, drop_path_prob=0.0):
        super(MBConvBlock, self).__init__()
        self.use_se = use_se
        self.drop_path = DropPath(drop_path_prob)
        
        # Expansion factor 4 to reduce parameters
        expanded_channels = in_channels * 4
        
        # Expansion
        self.expand_conv = nn.Conv2d(in_channels, expanded_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(expanded_channels)
        self.act = nn.SiLU(inplace=True)
        
        # Depthwise
        self.dw_conv = nn.Conv2d(expanded_channels, expanded_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(expanded_channels)
        
        # SE
        if use_se:
            self.se = SEBlock(expanded_channels)
        else:
            self.se = nn.Identity()
            
        # Projection
        self.project_conv = nn.Conv2d(expanded_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Residual connection logic
        self.has_residual = stride == 1 and in_channels == out_channels

    def forward(self, x):
        input_x = x
        
        # Expand
        out = self.act(self.bn1(self.expand_conv(x)))
        
        # Depthwise
        out = self.act(self.bn2(self.dw_conv(out)))
        
        # SE
        out = self.se(out)
        
        # Project
        out = self.bn3(self.project_conv(out))
        
        if self.has_residual:
            out = self.drop_path(out) + input_x
        else:
            out = self.drop_path(out)
            
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Reduced channel progression to fit under 5M parameters
        # Stem: 3 -> 16
        # Stage 1: 16 -> 32 (1 block)
        # Stage 2: 32 -> 64 (2 blocks)
        # Stage 3: 64 -> 96 (2 blocks)
        # Stage 4: 96 -> 160 (2 blocks)
        # Head: GAP -> FC (160 -> 10)
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 16 -> 32
        self.stage1 = nn.Sequential(
            MBConvBlock(16, 32, stride=1, use_se=False, drop_path_prob=0.0),
        )
        
        # Stage 2: 32 -> 64
        self.stage2 = nn.Sequential(
            MBConvBlock(32, 32, stride=1, use_se=True, drop_path_prob=0.05),
            MBConvBlock(32, 64, stride=2, use_se=True, drop_path_prob=0.10),
        )
        
        # Stage 3: 64 -> 96
        self.stage3 = nn.Sequential(
            MBConvBlock(64, 64, stride=1, use_se=True, drop_path_prob=0.10),
            MBConvBlock(64, 96, stride=2, use_se=True, drop_path_prob=0.15),
        )
        
        # Stage 4: 96 -> 160
        self.stage4 = nn.Sequential(
            MBConvBlock(96, 96, stride=1, use_se=True, drop_path_prob=0.20),
            MBConvBlock(96, 160, stride=2, use_se=True, drop_path_prob=0.25),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(160, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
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