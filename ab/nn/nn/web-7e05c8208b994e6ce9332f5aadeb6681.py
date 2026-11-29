import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: list) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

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
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # "Hybrid Fractal-Gated Network"
        #
        # Key Differences from Model to Improve (0.7655):
        # 1. Uses FractalBlocks (from Model 1, 74.66%) for capacity and parallelism.
        # 2. Uses a unique channel progression: 48, 96, 192, 384 (avoiding 64-128-256-512).
        # 3. Adds a "Gated" 1x1 convolution with BatchNorm at the end of each stage to
        #    provide a stable, gated residual-like connection before downsampling.
        # 4. Uses AvgPool2d for downsampling (consistent with Model 1's success).
        # 5. Adds a small FC layer before the final classifier to add capacity.
        #
        # Stages:
        # Stem: 3 -> 48
        # Stage 1: 48 -> 96 (FractalBlock + GatedProj + Pool)
        # Stage 2: 96 -> 192 (FractalBlock + GatedProj + Pool)
        # Stage 3: 192 -> 384 (FractalBlock + GatedProj + Pool)
        # Head: GAP -> FC(384) -> FC(384) -> FC(10)
        
        start_chan = 48
        
        self.entry = nn.Sequential(
            nn.Conv2d(c_in, start_chan, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(start_chan),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48 -> 96
        self.stage1_block = FractalBlock(3, start_chan, 0.0)
        self.stage1_proj = nn.Sequential(
            nn.Conv2d(start_chan, start_chan * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(start_chan * 2),
            nn.SiLU(inplace=True)
        )
        self.pool1 = nn.AvgPool2d(2)
        
        # Stage 2: 96 -> 192
        chan2 = start_chan * 2
        self.stage2_block = FractalBlock(3, chan2, 0.0)
        self.stage2_proj = nn.Sequential(
            nn.Conv2d(chan2, chan2 * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(chan2 * 2),
            nn.SiLU(inplace=True)
        )
        self.pool2 = nn.AvgPool2d(2)
        
        # Stage 3: 192 -> 384
        chan3 = chan2 * 2
        self.stage3_block = FractalBlock(3, chan3, 0.0)
        self.stage3_proj = nn.Sequential(
            nn.Conv2d(chan3, chan3 * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(chan3 * 2),
            nn.SiLU(inplace=True)
        )
        self.pool3 = nn.AvgPool2d(2)
        
        # Stage 4: 384 (No pool, just FractalBlock)
        chan4 = chan3 * 2
        self.stage4_block = FractalBlock(3, chan4, 0.0)
        
        self.final_channels = chan4
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier with an intermediate FC layer
        self.fc1 = nn.Linear(self.final_channels, self.final_channels)
        self.bn_fc = nn.BatchNorm1d(self.final_channels)
        self.fc2 = nn.Linear(self.final_channels, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.entry(x)
        
        # Stage 1
        x = self.stage1_block(x)
        x = self.stage1_proj(x)
        x = self.pool1(x)
        
        # Stage 2
        x = self.stage2_block(x)
        x = self.stage2_proj(x)
        x = self.pool2(x)
        
        # Stage 3
        x = self.stage3_block(x)
        x = self.stage3_proj(x)
        x = self.pool3(x)
        
        # Stage 4
        x = self.stage4_block(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        
        x = self.fc1(x)
        x = self.bn_fc(x)
        x = nn.SiLU(inplace=True)(x)
        x = self.fc2(x)
        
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