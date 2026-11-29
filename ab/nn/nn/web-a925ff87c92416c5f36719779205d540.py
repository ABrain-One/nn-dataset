import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DualBranchBlock(nn.Module):
    """
    A lightweight block that combines local convolution (3x3) with contextual 
    convolution (dilated 3x3) to capture multi-scale features efficiently.
    """
    def __init__(self, channels):
        super().__init__()
        # Branch 1: Local 3x3
        self.conv_local = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        
        # Branch 2: Contextual Dilated 3x3 (dilation=2)
        # Padding must be dilation * (kernel_size // 2) to maintain spatial size
        # For k=3, d=2: padding = 2 * 1 = 2
        self.conv_dilated = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        
        # Fusion: Concat -> 1x1 Conv to reduce back to original channels
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

    def forward(self, x):
        out1 = self.conv_local(x)
        out2 = self.conv_dilated(x)
        combined = torch.cat([out1, out2], dim=1)
        out = self.fuse(combined)
        # Residual connection
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        if len(in_shape) == 3:
            in_channels = in_shape[0]
        elif len(in_shape) == 4:
            in_channels = in_shape[1]
        else:
            in_channels = 3

        # Architecture Design for < 5M Parameters:
        # Stem: 3 -> 48
        # Stage 1: 48 channels, 32x32 -> 16x16 (Downsample)
        # Stage 2: 96 channels, 16x16 -> 8x8 (Downsample)
        # Stage 3: 192 channels, 8x8 -> 4x4 (Downsample)
        # Stage 4: 384 channels, 4x4
        
        # Parameter Count Estimation:
        # Stem: 3*48*3*3 = 1296
        # Stage 1 Blocks (2x):
        #   Local: 48*48*3*3 = 20736
        #   Dilated: 48*48*3*3 = 20736
        #   Fuse: 96*48*1*1 = 4608
        #   Total per block ~46k, x2 = 92k
        #   Downsample: 48*96*3*3 = 41472
        # Stage 2 Blocks (2x):
        #   Local: 96*96*3*3 = 82944
        #   Dilated: 96*96*3*3 = 82944
        #   Fuse: 192*96*1*1 = 18432
        #   Total per block ~184k, x2 = 368k
        #   Downsample: 96*192*3*3 = 165888
        # Stage 3 Blocks (2x):
        #   Local: 192*192*3*3 = 331776
        #   Dilated: 192*192*3*3 = 331776
        #   Fuse: 384*192*1*1 = 73728
        #   Total per block ~737k, x2 = 1474k
        #   Downsample: 192*384*3*3 = 663552
        # Stage 4 Blocks (2x):
        #   Local: 384*384*3*3 = 1327104
        #   Dilated: 384*384*3*3 = 1327104
        #   Fuse: 768*384*1*1 = 294912
        #   Total per block ~2.95M, x2 = 5.9M -> TOO HIGH.
        
        # Correction: Reduce Stage 4 channels to 192 (keep same as Stage 3) or reduce blocks.
        # Let's try:
        # Stem: 3->32
        # Stage 1: 32 (2 blocks) -> 64
        # Stage 2: 64 (2 blocks) -> 128
        # Stage 3: 128 (2 blocks) -> 256
        # Stage 4: 256 (2 blocks)
        
        # Recalculate with 32-64-128-256:
        # Stem: 3*32*3*3 = 864
        # Stage 1 (32ch):
        #   Block: 32*32*9*2 + 64*32 = 18432 + 2048 = 20480. x2 = 40960
        #   Down: 32*64*9 = 18432
        # Stage 2 (64ch):
        #   Block: 64*64*9*2 + 128*64 = 73728 + 8192 = 81920. x2 = 163840
        #   Down: 64*128*9 = 73728
        # Stage 3 (128ch):
        #   Block: 128*128*9*2 + 256*128 = 294912 + 32768 = 327680. x2 = 655360
        #   Down: 128*256*9 = 294912
        # Stage 4 (256ch):
        #   Block: 256*256*9*2 + 512*256 = 1179648 + 131072 = 1310720. x2 = 2621440
        # Classifier: 256*10 = 2560
        
        # Total approx: 0.8k + 59k + 237k + 950k + 2621k + 2.5k ~ 3.87M. This is safe.

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )
        
        # Stage 1: 32 channels
        self.stage1 = nn.Sequential(
            DualBranchBlock(32),
            DualBranchBlock(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        
        # Stage 2: 64 channels
        self.stage2 = nn.Sequential(
            DualBranchBlock(64),
            DualBranchBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 3: 128 channels
        self.stage3 = nn.Sequential(
            DualBranchBlock(128),
            DualBranchBlock(128),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 4: 256 channels
        self.stage4 = nn.Sequential(
            DualBranchBlock(256),
            DualBranchBlock(256)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, n_classes)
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