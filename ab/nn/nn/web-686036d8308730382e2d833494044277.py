import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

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

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (P1, P2, P4).
    Sequentially applies Channel Attention (CAM) then Spatial Attention (SAM).
    Channel attention learns "what" to focus on; spatial attention learns "where".
    The sequential (channel->spatial) order is empirically validated to outperform
    parallel and inverted schemes (P1, P2).
    """
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        # --- Channel Attention Module (CAM) ---
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(1, channels // reduction)
        # shared MLP processing both pooled descriptors
        self.cam = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        # --- Spatial Attention Module (SAM) ---
        # channel-wise avg & max -> concat (2 channels) -> conv -> sigmoid
        self.sam = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Channel attention: average + max pooling, shared MLP, sum, sigmoid
        avg = self.avg_pool(x)
        mx = self.max_pool(x)
        cam = torch.sigmoid(self.cam(avg) + self.cam(mx))  # (B, C, 1, 1)
        x = x * cam
        # Spatial attention: channel-wise avg + max, concat, conv, sigmoid
        s_avg = x.mean(dim=1, keepdim=True)
        s_max = x.max(dim=1, keepdim=True)[0]
        s = torch.cat([s_avg, s_max], dim=1)
        sam = self.sam(s)  # (B, 1, H, W)
        x = x * sam
        return x

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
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

class FractalResBlock(nn.Module):
    """
    R-CBAM style residual wrapper (P4): the FractalBlock transform is refined by
    sequential channel+spatial attention (CBAM) BEFORE the residual skip addition.
    This embeds attention directly inside the block's internal residual mapping.
    """
    def __init__(self, channels, depth, reduction=16):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.attention = CBAM(channels, reduction=reduction)
        self.drop_path = DropPath(0.0)

    def forward(self, x):
        out = self.branch(x)
        # R-CBAM: refine the branch output with sequential channel+spatial attention
        out = self.attention(out)
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10

        # Architecture Design:
        # Stem: 3 -> 64 (Light stem with GELU)
        # Stage 1: 64 channels, 32x32 (3 R-CBAM Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 R-CBAM Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 R-CBAM Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 R-CBAM Fractal Res Blocks, depth 1)

        # Key Modification: Replace channel-only SE attention with full CBAM
        # (sequential channel + spatial attention) embedded inside each residual
        # unit, following the R-CBAM design (P4). Spatial attention lets the
        # model localise discriminative regions, a new axis absent from the
        # previous best (which used SE + channel-only GCA).

        # Head: keep the channel-context GCA and add a lightweight spatial
        # attention (SAM-style) so the classifier sees both channel and spatial
        # recalibration before global pooling.

        stem_width = 64

        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )

        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )

        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )

        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )

        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )

        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )

        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )

        # Head: channel-context GCA (MLP with GELU) + SAM-style spatial attention
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        # Spatial attention at the head (SAM: channel-wise avg+max -> conv -> sigmoid)
        self.head_spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        self.classifier = nn.Linear(512, n_classes)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
        x = self.stage4(x)

        b, c, h, w = x.size()
        # Channel-context attention (GCA)
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled).view(b, c, 1, 1)
        x = x * context

        # Spatial attention (SAM) on the channel-refined features
        s_avg = x.mean(dim=1, keepdim=True)
        s_max = x.max(dim=1, keepdim=True)[0]
        spatial = self.head_spatial(torch.cat([s_avg, s_max], dim=1))
        x = x * spatial

        x = x.mean(dim=[2, 3])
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