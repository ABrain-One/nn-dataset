import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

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

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, use_bn=True):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class FractalBlock(nn.Module):
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)  

        # Use SiLU for consistency with Model 1's strong performance
        activation_layer = nn.SiLU(inplace=True)
        conv_layer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )
        norm_layer = nn.BatchNorm2d(channels)

        # Assemble Convolutional Sequence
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

class FractalDropPath(nn.Module):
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Unique channel progression to avoid standard ResNet/VGG patterns
        # Start with 40 channels
        start_chan = 40
        
        # Stem: 3 -> 40
        self.stem = ConvBlock(c_in, start_chan, kernel_size=3, stride=1, padding=1)
        
        # Stage 1: 40 -> 80
        # 2x FractalBlocks (depth 2)
        self.stage1_blocks = nn.ModuleList([
            FractalBlock(2, start_chan, 0.0),
            FractalBlock(2, start_chan, 0.0)
        ])
        self.stage1_down = ConvBlock(start_chan, start_chan * 2, kernel_size=3, stride=2, padding=1)
        
        # Stage 2: 80 -> 160
        cur_chan = start_chan * 2
        self.stage2_blocks = nn.ModuleList([
            FractalBlock(2, cur_chan, 0.0),
            FractalBlock(2, cur_chan, 0.0)
        ])
        self.stage2_down = ConvBlock(cur_chan, cur_chan * 2, kernel_size=3, stride=2, padding=1)
        
        # Stage 3: 160 -> 320
        cur_chan = cur_chan * 2
        self.stage3_blocks = nn.ModuleList([
            FractalBlock(2, cur_chan, 0.0),
            FractalBlock(2, cur_chan, 0.0)
        ])
        self.stage3_down = ConvBlock(cur_chan, cur_chan * 2, kernel_size=3, stride=2, padding=1)
        
        # Final channels
        self.final_channels = cur_chan * 2
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.final_channels, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        
        # Stage 1
        for block in self.stage1_blocks:
            x = block(x)
        x = self.stage1_down(x)
        
        # Stage 2
        for block in self.stage2_blocks:
            x = block(x)
        x = self.stage2_down(x)
        
        # Stage 3
        for block in self.stage3_blocks:
            x = block(x)
        x = self.stage3_down(x)
        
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