import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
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
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)
        
        # Core leaf: Depthwise Separable Conv with SiLU
        # This matches the "leaf" operation of Model 1 (the strongest model)
        activation_layer = nn.SiLU(inplace=True)
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)
        
        self.conv = nn.Sequential(
            conv_layer,
            norm_layer,
            activation_layer
        )

        if self.n_columns > 1:
            # Recursive structure: Left branch, Right Branch (sequential 2 blocks), Join
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = nn.Identity() # We use simple addition instead of FractalDropPath to keep params low and flow stable
            
            # Optional DropPath for regularization in deep fractals
            self.drop_path = DropPath(dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        
        # Combine branches
        # Using addition (residual-like) rather than averaging to maintain signal magnitude
        combined = out_left + out_right
        
        # Apply drop path if training and prob > 0
        combined = self.drop_path(combined)
        
        return combined

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # "Deep Fractal Hierarchical Network" - Compact Version
        # 
        # Key Differences from Model 1 (74.66%):
        # 1. Depth: Model 1 uses 3 stages. This uses 4 stages to increase hierarchical abstraction.
        # 2. Channels: Model 1 uses 64->128->256. This uses 32->64->128->256 (avoids standard 64-128-256-512 progression).
        # 3. Structure: Model 1 has 1 FractalBlock per stage. This uses 2 FractalBlocks per stage for more capacity/depth within the same spatial resolution.
        # 4. Pooling: Uses AvgPool (like Model 1) but with a different channel width.
        # 
        # Parameter Budget Check:
        # Stem: 3->32 (3*3): ~288
        # Stage 1 (32): 2 FractalBlocks (n=3).
        #   Leaf: DW(32,32,3x3) ~ 900 + PW(32,32) ~ 1024 + BN ~ 64 = ~2k
        #   n=3 block: 9 leaves.
        #   2 * 9 * 2k = 36k.
        # Stage 2 (64): 2 FractalBlocks (n=3).
        #   Leaf: DW(64,64) ~ 1800 + PW(64,64) ~ 4096 + BN ~ 128 = ~6k
        #   2 * 9 * 6k = 108k.
        # Stage 3 (128): 2 FractalBlocks (n=3).
        #   Leaf: DW(128,128) ~ 3600 + PW(128,128) ~ 16384 + BN ~ 256 = ~20k
        #   2 * 9 * 20k = 360k.
        # Stage 4 (256): 2 FractalBlocks (n=3).
        #   Leaf: DW(256,256) ~ 7200 + PW(256,256) ~ 65536 + BN ~ 512 = ~73k
        #   2 * 9 * 73k = 1.31M.
        # Total Conv Params: ~0.04M + 0.11M + 0.36M + 1.31M = 1.82M.
        # Plus Stem, Transitions, Classifier.
        # Transitions (1x1 convs):
        # 32->64: 2k
        # 64->128: 8k
        # 128->256: 32k
        # Classifier: 256*10 = 2.5k
        # Total ~ 2.0M. Well under 5M.

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 channels
        self.stage1_blocks = nn.Sequential(
            FractalBlock(3, 32, 0.0),
            FractalBlock(3, 32, 0.0),
        )
        self.pool1 = nn.AvgPool2d(2)
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 64 channels
        self.stage2_blocks = nn.Sequential(
            FractalBlock(3, 64, 0.0),
            FractalBlock(3, 64, 0.0),
        )
        self.pool2 = nn.AvgPool2d(2)
        self.trans2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 128 channels
        self.stage3_blocks = nn.Sequential(
            FractalBlock(3, 128, 0.0),
            FractalBlock(3, 128, 0.0),
        )
        self.pool3 = nn.AvgPool2d(2)
        self.trans3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 256 channels
        self.stage4_blocks = nn.Sequential(
            FractalBlock(3, 256, 0.0),
            FractalBlock(3, 256, 0.0),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        
        x = self.stage1_blocks(x)
        x = self.pool1(x)
        x = self.trans1(x)
        
        x = self.stage2_blocks(x)
        x = self.pool2(x)
        x = self.trans2(x)
        
        x = self.stage3_blocks(x)
        x = self.pool3(x)
        x = self.trans3(x)
        
        x = self.stage4_blocks(x)
        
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