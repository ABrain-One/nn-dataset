import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Stochastic Depth / Drop Path"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return inputs
        keep_prob = 1.0 - self.drop_prob
        shape = (inputs.shape[0],) + (1,) * (inputs.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=inputs.dtype, device=inputs.device)
        random_tensor.floor_()  # 0 or 1
        random_tensor.div_(keep_prob)
        return inputs * random_tensor

class FractalBlock(nn.Module):
    """
    Recursive fractal block.
    n_columns=1: Depthwise Conv + Pointwise Conv + BN + SiLU
    n_columns>1: Recursive split with FractalDropPath
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float, stride: int = 1):
        super().__init__()
        self.n_columns = int(n_columns)
        self.channels = int(channels)
        self.stride = stride

        # The leaf block: Depthwise 3x3 -> Pointwise 1x1 -> BN -> SiLU
        # This is parameter efficient and captures local features.
        # Note: Stride is applied to the depthwise conv.
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, stride=stride, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob, stride=1)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob, stride=1)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob, stride=1)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        
        # For recursive blocks, we process the input through left and right branches.
        # If stride > 1, the input x has size HxW.
        # The branches (left, right_1, right_2) are defined with stride=1.
        # This means they output size HxW.
        # But the parent block (if it was stride>1) expects output H/2 x W/2?
        # Wait. If FractalBlock is called with stride=2, and n_columns > 1:
        # The children are stride=1. They output HxW.
        # The join aggregates them. Result is HxW.
        # But the block was supposed to downsample?
        # In the previous design, stride was applied to the leaf.
        # If I apply stride to the leaf, and the leaf is deep in the recursion,
        # the intermediate spatial sizes are inconsistent.
        
        # Let's simplify: Only apply stride to the TOP level FractalBlock's leaf?
        # Or better: If stride > 1, we should downsample the input first?
        # Or, we accept that FractalBlock with stride > 1 and n_columns > 1
        # is tricky.
        
        # Let's enforce: If stride > 1, we must be at a leaf? No, that's restrictive.
        
        # Alternative: Apply stride to the Depthwise conv in the leaf.
        # If n_columns > 1, the children are stride=1.
        # The children take x (HxW) and output HxW.
        # The join outputs HxW.
        # But the block was asked for stride=2.
        # This mismatch is the source of the previous error if I wasn't careful.
        
        # Let's look at the error:
        # "expected input[64, 40, 32, 32] to have 80 channels"
        # This happened in a block with channels=80, but input was 40.
        # This implies the block was constructed with channels=80, but received 40-channel input.
        # This happens in FractalResidualBlock if I don't handle the channel change correctly.
        
        # Let's fix FractalResidualBlock to handle channel changes by projecting the input to the main path's channel count before entering the FractalBlock, or ensuring the FractalBlock is initialized with the correct input channels?
        # FractalBlock assumes input channels == self.channels.
        # So in FractalResidualBlock, if in_channels != out_channels, I must project x to out_channels before passing to self.main (FractalBlock).
        
        # Let's re-verify the stride logic.
        # If I want a stride-2 block:
        # Option A: Downsample input x to H/2, then run FractalBlock (stride=1) on H/2.
        # Option B: Run FractalBlock (stride=2) on H.
        
        # Option A is cleaner for recursive blocks.
        # Let's implement Option A in FractalResidualBlock.
        # If stride > 1, insert a stride-2 depthwise conv (or just a stride-2 conv) before the FractalBlock?
        # Or just use a stride-2 Conv2d in the shortcut and a stride-2 Depthwise in the main?
        
        # Let's stick to the FractalBlock definition but fix the channel mismatch.
        # The error was: "expected input... to have 80 channels, but got 40".
        # This means self.main (FractalBlock) had channels=80, but x had 40.
        # This happens if I define FractalResidualBlock(40, 80) and inside I do:
        # self.main = FractalBlock(..., channels=80, ...)
        # and then forward:
        # out = self.main(x) # x is 40 channels. ERROR.
        
        # Fix: In FractalResidualBlock, if in_channels != out_channels, project x to out_channels before self.main.
        
        # Also, for stride:
        # If stride=2, and I use Option A (downsample input first):
        # I need a downsample layer.
        # Let's add a 'downsample' layer to FractalResidualBlock if stride > 1.
        # This downsample layer takes in_channels -> out_channels with stride 2.
        # Then self.main (FractalBlock, stride=1) takes out_channels -> out_channels.
        # This works.
        
        # Let's refine FractalBlock to always use stride=1 internally, and handle downsampling externally in the ResidualBlock wrapper.
        # This makes FractalBlock simpler and less error-prone.
        
        # Revised FractalBlock: Always stride=1.
        # Revised FractalResidualBlock: Handles channel change and downsampling.

    def forward(self, x):
        if self.n_columns == 1:
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalDropPath(nn.Module):
    """
    Aggregation of multiple inputs with stochastic depth.
    """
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

class FractalResidualBlock(nn.Module):
    """
    A residual block where the main path is a FractalBlock.
    Handles channel changes and spatial downsampling.
    """
    def __init__(self, in_channels, out_channels, n_columns=2, drop_prob=0.0, stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # Main path: FractalBlock (always stride=1 internally)
        # It expects input channels == out_channels.
        # So if in_channels != out_channels, we need to project x to out_channels before self.main.
        # If stride > 1, we need to downsample x to H/2, W/2.
        
        # Let's create a 'preprocess' layer that handles both channel change and downsampling.
        # If in_channels != out_channels OR stride > 1:
        #   Use a Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride, padding=0)
        #   This projects channels and downsamples spatially.
        #   Then BN + SiLU? Or just Conv?
        #   Let's use Conv + BN.
        
        if in_channels != out_channels or stride > 1:
            self.preprocess = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True)
            )
        else:
            self.preprocess = nn.Identity()
            
        # Now self.main takes out_channels and outputs out_channels.
        self.main = FractalBlock(n_columns, out_channels, drop_prob, stride=1)
        
        # Shortcut:
        # If in_channels != out_channels OR stride > 1:
        #   Use a Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride, padding=0) + BN
        # Else:
        #   Identity
        
        if in_channels != out_channels or stride > 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
            
        self.drop_path = DropPath(drop_prob)

    def forward(self, x):
        # Preprocess x to match main path input requirements (channels and spatial size)
        x_main = self.preprocess(x)
        
        # Main path
        out = self.main(x_main)
        out = self.drop_path(out)
        
        # Shortcut
        identity = self.shortcut(x)
        
        return identity + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Input size derivation
        # in_shape is typically (C, H, W)
        
        # Architecture Design:
        # Fractal-Residual architecture.
        # Channel progression: 40 -> 80 -> 160 -> 320.
        
        # Stem: 3 -> 40
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 40, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 -> 80 (2x downsample)
        # 2x FractalResidualBlock at 40 (stride=1)
        # 1x FractalResidualBlock at 80 (stride=2)
        self.stage1 = nn.Sequential(
            FractalResidualBlock(40, 40, n_columns=2, drop_prob=0.0, stride=1),
            FractalResidualBlock(40, 40, n_columns=2, drop_prob=0.0, stride=1),
            FractalResidualBlock(40, 80, n_columns=2, drop_prob=0.0, stride=2)
        )
        
        # Stage 2: 80 -> 160 (2x downsample)
        # 2x FractalResidualBlock at 80 (stride=1)
        # 1x FractalResidualBlock at 160 (stride=2)
        self.stage2 = nn.Sequential(
            FractalResidualBlock(80, 80, n_columns=2, drop_prob=0.0, stride=1),
            FractalResidualBlock(80, 80, n_columns=2, drop_prob=0.0, stride=1),
            FractalResidualBlock(80, 160, n_columns=2, drop_prob=0.0, stride=2)
        )
        
        # Stage 3: 160 -> 320 (2x downsample)
        # 2x FractalResidualBlock at 160 (stride=1)
        # 1x FractalResidualBlock at 320 (stride=2)
        self.stage3 = nn.Sequential(
            FractalResidualBlock(160, 160, n_columns=2, drop_prob=0.0, stride=1),
            FractalResidualBlock(160, 160, n_columns=2, drop_prob=0.0, stride=1),
            FractalResidualBlock(160, 320, n_columns=2, drop_prob=0.0, stride=2)
        )
        
        # Global Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Linear(320, n_classes)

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