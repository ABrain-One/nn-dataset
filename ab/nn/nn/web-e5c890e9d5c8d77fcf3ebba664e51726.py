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

class FractalBlock(nn.Module):
    """
    Recursive fractal structure inspired by Model 1.
    n_columns=1: Simple Depthwise Separable block.
    n_columns>1: Splits input into Left and Right (sequential) branches, processes them, and joins via FractalDropPath.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Base unit: Depthwise + Pointwise (EfficientNet style)
        self.conv_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)

        if self.n_columns > 1:
            # Recursive structure
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)
            
            # Projection to ensure output matches input channels (though they do here, 
            # the join mechanism averages, so we might need a scaling or just let it be)
            # The original model just averaged. We stick to that.
        else:
            self.left = None
            self.right_1 = None
            self.right_2 = None
            self.join = None

    def forward(self, x):
        if self.n_columns == 1:
            # Base case: Standard Depthwise Separable block
            out = self.conv_dw(x)
            out = self.bn_dw(out)
            out = self.act(out)
            out = self.conv_pw(out)
            out = self.bn_pw(out)
            out = self.act(out)
            # Residual connection for stability
            return x + out
        
        # Recursive case
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        # Join via stochastic depth averaging
        return self.join([out_left, out_right])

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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input size
        # in_shape is typically (C, H, W)
        if len(in_shape) == 3:
            c_in = in_shape[0]
            h_in = in_shape[1]
            w_in = in_shape[2]
        else:
            c_in = 3
            h_in = 32
            w_in = 32

        # Architecture Design:
        # Combines Model 1's Fractal Depthwise blocks with Model 2's "Wide" early features 
        # and Model 3's simple residual flow, but with a unique channel progression.
        
        # Channel progression: 48 -> 96 -> 192 -> 384 (avoiding 64-128-256-512)
        # We use FractalBlocks (n_columns=2) to increase effective depth without parameter explosion.
        
        # Stem
        self.stem = ConvBlock(c_in, 48, kernel_size=3, stride=1, padding=1)
        
        # Stage 1: 48 channels, size H/2
        self.stage1 = nn.Sequential(
            FractalBlock(2, 48, 0.0),
            FractalBlock(2, 48, 0.0),
            ConvBlock(48, 96, kernel_size=3, stride=2, padding=1),
            FractalBlock(2, 96, 0.0),
        )
        
        # Stage 2: 96 channels, size H/4
        self.stage2 = nn.Sequential(
            FractalBlock(2, 96, 0.0),
            FractalBlock(2, 96, 0.0),
            ConvBlock(96, 192, kernel_size=3, stride=2, padding=1),
            FractalBlock(2, 192, 0.0),
        )
        
        # Stage 3: 192 channels, size H/8
        self.stage3 = nn.Sequential(
            FractalBlock(2, 192, 0.0),
            FractalBlock(2, 192, 0.0),
            ConvBlock(192, 384, kernel_size=3, stride=2, padding=1),
            FractalBlock(2, 384, 0.0),
        )
        
        # Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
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