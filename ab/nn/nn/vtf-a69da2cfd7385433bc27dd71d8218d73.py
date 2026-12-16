import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

# -------------------------------------------------
# Wrapper & Helpers (FIXED)
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower(): continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4: return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3: return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# AMP / Hyperparams (FIXED)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Attention Pooling Module
# -------------------------------------------------
class AttentionPool(nn.Module):
    """
    Combines channel attention (SE-style) and spatial attention to produce
    a richer global pooled representation than simple average pooling.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel attention (SE-style)
        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid()
        )
        # Spatial attention
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        
        # Channel attention
        ca = self.channel_mlp(x)  # (B, C)
        x_ca = x * ca.unsqueeze(-1).unsqueeze(-1)
        
        # Spatial attention
        avg_pool = x.mean(dim=1, keepdim=True)
        max_pool = x.max(dim=1, keepdim=True)[0]
        sa = self.spatial_mlp(torch.cat([avg_pool, max_pool], dim=1))  # (B, 1, H, W)
        x_sa = x * sa
        
        # Combine: average of attended features
        pooled = (x_ca.mean(dim=[2, 3]) + x_sa.mean(dim=[2, 3])) / 2.0
        
        return pooled

# -------------------------------------------------
# Gated Fusion
# -------------------------------------------------
class GatedFusion(nn.Module):
    """
    Learns a per-sample gate to combine two feature vectors.
    """
    def __init__(self, dim_a, dim_b, dim_out):
        super().__init__()
        self.proj_a = nn.Linear(dim_a, dim_out)
        self.proj_b = nn.Linear(dim_b, dim_out)
        self.gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out),
            nn.Sigmoid()
        )
        self.out = nn.Linear(dim_out, dim_out)

    def forward(self, a, b):
        pa = self.proj_a(a)
        pb = self.proj_b(b)
        g = self.gate(torch.cat([pa, pb], dim=1))
        fused = g * pa + (1 - g) * pb
        return self.out(fused)

# -------------------------------------------------
# Fractal Components
# -------------------------------------------------
def drop_conv3x3_block(in_channels, out_channels, stride=1, padding=1, bias=False, dropout_prob=0.0):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.GELU(),
        nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
    )

class FractalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.num_columns = int(num_columns)
        depth = 2 ** max(self.num_columns - 1, 0)
        blocks = []
        for i in range(depth):
            level = nn.ModuleList()
            for j in range(self.num_columns):
                if (i + 1) % (2 ** j) == 0:
                    in_ch_ij = in_channels if (i + 1 == 2 ** j) else out_channels
                    level.append(drop_conv3x3_block(in_ch_ij, out_channels, dropout_prob=dropout_prob))
            blocks.append(level)
        self.blocks = nn.ModuleList(blocks)
        self.use_checkpoint_per_subblock = False

    def forward(self, x):
        outs = [x] * self.num_columns
        for level_block in self.blocks:
            outs_i = [blk(inp) for blk, inp in zip(level_block, outs)]
            joined = torch.stack(outs_i, dim=0).mean(dim=0)
            outs[:len(level_block)] = [joined] * len(level_block)
        return outs[0]

class FractalUnit(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.block(x))

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "EnhancedFusion"
        self.use_amp = prm.get("use_amp", False)
        self.dropout_prob = float(prm.get('dropout', 0.1))

        # B3: globally pooled (truncate=1 gives pooled vector)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=1).to(device)
        # B1: spatial features (truncate=2 gives spatial map)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()

        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        dp = self.dropout_prob

        with torch.no_grad():
            # B3 output: pooled vector
            feat_a = self.backbone_a(dummy)
            if feat_a.dim() == 4:
                feat_a = adaptive_pool_flatten(feat_a)
            dim_a = feat_a.shape[1]

            # B1 output: spatial features
            feat_b = self.backbone_b(dummy)
            if feat_b.dim() == 2:
                feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
            dim_b = feat_b.shape[1]
            spatial_size = feat_b.shape[2]

            # Resize B1 spatial to 14x14 for fractal processing
            if spatial_size != 14:
                feat_b_resized = F.interpolate(feat_b, size=(14, 14), mode='nearest')
            else:
                feat_b_resized = feat_b

        # Build B1 processing pipeline: fractal convs + attention pool
        curr_ch = dim_b
        channels = [64 * (2 ** i) for i in range(2)]
        self.features = nn.ModuleList()
        for i, out_ch in enumerate(channels):
            self.features.append(FractalUnit(curr_ch, out_ch, 2, 0.15, dp))
            curr_ch = out_ch

        # After 2 fractal units: 64 -> 128 channels, spatial 14->7->3
        final_ch = curr_ch  # 128

        # Attention pool on B1's processed features
        self.b1_attn_pool = AttentionPool(final_ch, reduction=8).to(self.device)

        # Gated fusion: combines B3 pooled vector and B1 attention-pooled vector
        self.fusion = GatedFusion(dim_a, final_ch, 512).to(self.device)

        # Classifier
        self.classifier = nn.Linear(512, num_classes).to(self.device)
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        # B3: global pooled vector
        f_a = self.backbone_a(x)
        if f_a.dim() == 4:
            f_a = adaptive_pool_flatten(f_a)

        # B1: spatial features -> resize to 14x14 -> fractal convs -> attention pool
        f_b = self.backbone_b(x)
        if f_b.dim() == 2:
            f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        if f_b.shape[2] != 14:
            f_b = F.interpolate(f_b, size=(14, 14), mode='nearest')

        # Apply fractal conv units
        for feat in self.features:
            f_b = feat(f_b)

        # Attention pool B1 features
        f_b_pooled = self.b1_attn_pool(f_b)

        # Gated fusion
        fused = self.fusion(f_a, f_b_pooled)

        if is_probing:
            return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
        )
        self._scaler = make_scaler(enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = self.criterion(outputs, labels)

                if not torch.isfinite(loss):
                    continue

                if self.use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                    self.optimizer.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()