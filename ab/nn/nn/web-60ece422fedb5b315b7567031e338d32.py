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

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block from Model 1.
    n_columns=3 means: Left(2) + Right(2) + Join.
    This creates a deep, hierarchical representation with shared structure.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # Depthwise Separable Conv: Efficient spatial mixing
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 48 -> 96 -> 192 -> 384
        # This matches the model to improve in capacity but uses Fractal Blocks instead of GatedResidual.
        
        # Stem: 3 -> 48
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True)
        )

        # Stage 1: 48 -> 96
        # We use FractalBlock with n_columns=3.
        # To ensure unique identity and avoid being "too similar" to Model 1 (which used n=3 everywhere),
        # we vary the depth or structure slightly if needed, but Model 1 is the strongest.
        # Let's stick to the proven FractalBlock structure but perhaps adjust channel counts or block count.
        # Model 1: 3 stages, 3 FractalBlocks per stage? No, Model 1 had 1 FractalBlock per stage in the loop.
        # Wait, Model 1 loop: `for i in range(total_blocks): blocks.append(FractalBlock(3, cur_chan...))`
        # So Model 1 had 1 FractalBlock per stage.
        
        # To improve, let's increase depth slightly or use a different combination.
        # Design 1 (77.09%) used GatedResidual.
        # Let's try FractalBlocks but with a slightly deeper configuration or different channel widths.
        
        # Let's use the exact FractalBlock from Model 1, as it was 74.66% with 1.23M params.
        # My target is to beat 76.55%.
        
        # Architecture:
        # Stem: 3 -> 48
        # Stage 1: 48 (Fractal) -> Pool -> 96
        # Stage 2: 96 (Fractal) -> Pool -> 192
        # Stage 3: 192 (Fractal) -> Pool -> 384
        # Head: GAP -> FC
        
        # To differentiate from Model 1 (which used ReLU in stem/trans and AvgPool), 
        # I will use SiLU everywhere and AdaptiveAvgPool.
        # Also, I will add a second FractalBlock in each stage to increase depth without too many params?
        # FractalBlock(3) has significant params.
        # Let's stick to 1 FractalBlock per stage but increase the channels slightly?
        # Model 1: 64, 128, 256.
        # Model to improve: 48, 96, 192, 384.
        
        # Let's use the channel widths from the model to improve (48, 96, 192, 384) 
        # but replace GatedResidual with FractalBlocks.
        
        self.stage1 = nn.Sequential(
            FractalBlock(3, 48, 0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True)
        )
        
        self.stage2 = nn.Sequential(
            FractalBlock(3, 96, 0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(96, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        
        self.stage3 = nn.Sequential(
            FractalBlock(3, 192, 0.0),
            nn.AvgPool2d(2),
            nn.Conv2d(192, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True)
        )
        
        # Final Refinement Block
        self.head = FractalBlock(3, 384, 0.0)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        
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