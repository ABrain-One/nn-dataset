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

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs):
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
        # Depthwise Separable Convolution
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

class MultiScaleFractalBlock(nn.Module):
    """
    Combines FractalBlock (Model 1) with a 1x1 pointwise path.
    This adds capacity for global mixing within the block while retaining the
    recursive depthwise-separable structure.
    """
    def __init__(self, in_ch, out_ch, n_columns=2, drop_prob=0.0):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        
        # Fractal Path
        self.fractal = FractalBlock(n_columns, in_ch, drop_prob)
        
        # Pointwise Path (Global mixing)
        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        
        # Residual Projection
        if in_ch != out_ch:
            self.res_proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.res_proj = nn.Identity()
            
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        identity = self.res_proj(x)
        
        # Fractal output is in_ch
        f_out = self.fractal(x)
        
        # Pointwise output is out_ch
        p_out = self.pw_conv(x)
        p_out = self.pw_bn(p_out)
        
        # Align channels: Fractal path needs projection if in_ch != out_ch
        if self.in_ch != self.out_ch:
            # We need to project the fractal output to out_ch
            # Since FractalBlock keeps channels same, we add a projection here
            f_out_proj = self.pw_conv(f_out) # Reusing pw_conv for projection is parameter efficient
            f_out_proj = self.pw_bn(f_out_proj)
            combined = f_out_proj + p_out
        else:
            combined = f_out + p_out
            
        out = identity + combined
        return self.act(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1]
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48, 96, 192, 384 (Avoids 64-128-256-512)
        # Depth:
        # Stem: 3 -> 48
        # Stage 1: 48 (2 blocks) -> Pool -> 96
        # Stage 2: 96 (2 blocks) -> Pool -> 192
        # Stage 3: 192 (2 blocks) -> Pool -> 384
        # Stage 4: 384 (2 blocks) -> GAP
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 48
        self.stage1_blocks = nn.Sequential(
            MultiScaleFractalBlock(48, 48, n_columns=2),
            MultiScaleFractalBlock(48, 48, n_columns=2),
        )
        self.pool1 = nn.AvgPool2d(2)
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 96
        self.stage2_blocks = nn.Sequential(
            MultiScaleFractalBlock(96, 96, n_columns=2),
            MultiScaleFractalBlock(96, 96, n_columns=2),
        )
        self.pool2 = nn.AvgPool2d(2)
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 192
        self.stage3_blocks = nn.Sequential(
            MultiScaleFractalBlock(192, 192, n_columns=2),
            MultiScaleFractalBlock(192, 192, n_columns=2),
        )
        self.pool3 = nn.AvgPool2d(2)
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 384
        self.stage4_blocks = nn.Sequential(
            MultiScaleFractalBlock(384, 384, n_columns=2),
            MultiScaleFractalBlock(384, 384, n_columns=2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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