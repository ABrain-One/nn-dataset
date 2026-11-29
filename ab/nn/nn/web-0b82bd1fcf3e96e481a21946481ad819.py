import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture Design:
        # Stem: 3 -> 32
        # Stage 1: 32 channels, 32x32 (2 Blocks)
        # Transition 1: 32 -> 64, 32x32 -> 16x16
        # Stage 2: 64 channels, 16x16 (2 Blocks)
        # Transition 2: 64 -> 128, 16x16 -> 8x8
        # Stage 3: 128 channels, 8x8 (2 Blocks)
        # Transition 3: 128 -> 256, 8x8 -> 4x4
        # Stage 4: 256 channels, 4x4 (1 Block)
        #
        # This uses a unique channel progression (32-64-128-256) and a novel "Dual-Path" block design
        # combining depthwise convolutions with channel attention and residual connections.

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )

        # Stage 1
        self.stage1 = nn.Sequential(
            DualPathBlock(32),
            DualPathBlock(32)
        )

        # Transition 1
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )

        # Stage 2
        self.stage2 = nn.Sequential(
            DualPathBlock(64),
            DualPathBlock(64)
        )

        # Transition 2
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )

        # Stage 3
        self.stage3 = nn.Sequential(
            DualPathBlock(128),
            DualPathBlock(128)
        )

        # Transition 3
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )

        # Stage 4
        self.stage4 = nn.Sequential(
            DualPathBlock(256)
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)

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
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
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

class DualPathBlock(nn.Module):
    """
    A block with two parallel paths:
    1. Depthwise Separable Conv path with SE attention
    2. Identity path
    Combined with residual connection.
    """
    def __init__(self, channels):
        super(DualPathBlock, self).__init__()
        
        # Path 1: Depthwise Separable Conv
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.SiLU(inplace=True)
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        # SE Block
        self.se = SEBlock(channels, reduction=4)
        
    def forward(self, x):
        # Path 1
        out = self.dw_conv(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.pw_conv(out)
        out = self.bn2(out)
        
        # Apply SE
        out = self.se(out)
        
        # Residual connection
        out = out + x
        
        # Final activation
        out = self.act1(out)
        
        return out

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block with reduced channels.
    """
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        mid = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y