import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers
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
# AMP / Hyperparams
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Generated Conv Block (Crucial Fix)
# -------------------------------------------------
def drop_conv3x3_block(in_channels, out_channels, stride=1, padding=1, bias=False, dropout_prob=0.0):
    return nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.GELU(),
        nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
    )

# -------------------------------------------------
# Fractal Components (Using drop_conv3x3_block)
# -------------------------------------------------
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
# Lightweight Spatial SE (Channel + Spatial attention)
# -------------------------------------------------
class SpatialSE(nn.Module):
    """Combined channel and spatial attention recalibration."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        # Channel SE
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        # Spatial attention (1x1 to keep it cheap)
        self.spatial_fc = nn.Conv2d(2, 1, kernel_size=1)

    def forward(self, x):
        # Channel attention
        z_c = x.mean(dim=(2, 3), keepdim=True)
        h = self.fc1(z_c)
        h = nn.GELU()(h)
        h = self.fc2(h)
        s_c = torch.sigmoid(h)
        # Spatial attention
        z_max = x.max(dim=1, keepdim=True)[0]
        z_avg = x.mean(dim=1, keepdim=True)
        z_s = torch.cat([z_max, z_avg], dim=1)
        s_s = torch.sigmoid(self.spatial_fc(z_s))
        out = x * s_c * s_s
        return out

# -------------------------------------------------
# Lightweight Gated Cross-Modal Fusion (1x1 convs only)
# -------------------------------------------------
class GatedFusion(nn.Module):
    """Lightweight gated fusion of two feature maps into a small common channel count."""
    def __init__(self, ch_a, ch_b, common=192):
        super().__init__()
        self.common = common
        self.proj_a = nn.Conv2d(ch_a, common, 1, bias=False)
        self.proj_b = nn.Conv2d(ch_b, common, 1, bias=False)
        # Gate: small 1x1 conv producing per-channel gate
        self.gate = nn.Sequential(
            nn.Conv2d(common * 2, common, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(common, common, 1, bias=False),
            nn.Sigmoid()
        )
        # Light refinement 1x1
        self.fuse_conv = nn.Conv2d(common, common, 1, bias=False)
        self.norm = nn.GroupNorm(8, common)

    def forward(self, fa, fb):
        if fa.shape[-2:] != fb.shape[-2:]:
            fb = nn.functional.interpolate(fb, size=fa.shape[-2:], mode='bilinear', align_corners=False)
        pa = self.proj_a(fa)
        pb = self.proj_b(fb)
        g = self.gate(torch.cat([pa, pb], dim=1))
        fused = g * pa + (1 - g) * pb
        fused = self.norm(self.fuse_conv(fused))
        return fused

# -------------------------------------------------
# Net (Multi-Scale Gated Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_GatedFusion_SE"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.dropout_prob = dropout_prob

        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)

            fa_spatial = self.backbone_a(dummy)
            fb_spatial = self.backbone_b(dummy)

            ch_a = fa_spatial.shape[1]
            ch_b = fb_spatial.shape[1]

            common_ch = 192
            self.gated_fusion = GatedFusion(ch_a, ch_b, common=common_ch).to(self.device)
            self.spatial_se = SpatialSE(common_ch, reduction=16).to(self.device)

            fused_spatial = self.gated_fusion(fa_spatial, fb_spatial)
            fused_spatial = self.spatial_se(fused_spatial)
            fused_vec = adaptive_pool_flatten(fused_spatial)

            dim_fused = fused_vec.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.classifier = self.classifier.to(self.device)
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        fa = self.backbone_a(x)
        fb = self.backbone_b(x)

        fused_spatial = self.gated_fusion(fa, fb)
        fused_spatial = self.spatial_se(fused_spatial)

        fused = adaptive_pool_flatten(fused_spatial)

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