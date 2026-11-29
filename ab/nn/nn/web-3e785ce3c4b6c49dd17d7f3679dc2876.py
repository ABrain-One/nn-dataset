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

class SqueezeExcite(nn.Module):
    def __init__(self, in_ch, se_ratio=8):
        super(SqueezeExcite, self).__init__()
        se_ch = max(4, int(in_ch // se_ratio))
        self.fc = nn.Sequential(
            nn.Linear(in_ch, se_ch, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(se_ch, in_ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1)
        y = y.view(b, c)
        y = self.fc(y)
        y = y.view(b, c, 1, 1)
        return x * y

class FusionBlock(nn.Module):
    """
    A hybrid block that fuses a depthwise-separable path (Model 1/Design 1) 
    with a pointwise path, controlled by a Squeeze-Excitation gate (Model 3/Design 3).
    """
    def __init__(self, channels, drop_path_prob=0.0):
        super(FusionBlock, self).__init__()
        
        # Path 1: Depthwise Separable (Spatial mixing)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        
        # Path 2: Pointwise (Channel mixing)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        
        # Shared Activation
        self.act = nn.SiLU(inplace=True)
        
        # Squeeze-Excitation Gate
        self.se = SqueezeExcite(channels, se_ratio=4)
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        identity = x
        
        # Process Path 1
        out1 = self.dw_conv(x)
        out1 = self.bn_dw(out1)
        out1 = self.act(out1)
        
        # Process Path 2
        out2 = self.pw_conv(x)
        out2 = self.bn_pw(out2)
        out2 = self.act(out2)
        
        # Fuse
        fused = out1 + out2
        
        # Gate
        gated = self.se(fused)
        
        # Residual
        out = identity + gated
        return self.drop_path(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (2x downsample)
        # Stage 2: 96 -> 192 (2x downsample)
        # Stage 3: 192 -> 384 (2x downsample)
        # Head: GAP -> FC
        
        # We use a unique channel progression: 48, 96, 192, 384
        # This avoids the standard 64-128-256-512.
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        self.stage1 = nn.Sequential(
            FusionBlock(48),
            FusionBlock(48),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            FusionBlock(96),
            FusionBlock(96),
        )
        
        # Stage 2: 96 -> 192
        self.stage2 = nn.Sequential(
            FusionBlock(96),
            FusionBlock(96),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            FusionBlock(192),
            FusionBlock(192),
        )
        
        # Stage 3: 192 -> 384
        self.stage3 = nn.Sequential(
            FusionBlock(192),
            FusionBlock(192),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            FusionBlock(384),
            FusionBlock(384),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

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