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
# Lightweight Cross-Attention on Spatial Tokens
# -------------------------------------------------
class SpatialCrossAttention(nn.Module):
    """
    Bidirectional cross-attention between two spatial feature maps.
    Operates on (B, C, H, W) tensors. Single attention head for efficiency.
    Returns a (B, 2*dim_out) vector: concat of bilinear product pool and sum pool.
    """
    def __init__(self, dim_a, dim_b, dim_out=128):
        super().__init__()
        self.dim_out = dim_out

        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)

        self.q_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)

        self.q_b = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.k_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)
        self.v_a = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)

        self.out_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False)

        # Learnable residual scaling, init to 0 for safe start
        self.scale_a = nn.Parameter(torch.zeros(1))
        self.scale_b = nn.Parameter(torch.zeros(1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))

    def _attn(self, q, k, v):
        B, C, H, W = q.shape
        q = q.flatten(2)
        k = k.flatten(2)
        v = v.flatten(2)
        scale = 1.0 / np.sqrt(C)
        attn = (q.transpose(1, 2) @ k) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v.transpose(1, 2)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        return out

    def forward(self, feat_a, feat_b):
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)

        attn_1 = self.out_proj(self._attn(self.q_a(a), self.k_b(b), self.v_b(b)))
        attn_2 = self.out_proj(self._attn(self.q_b(b), self.k_a(a), self.v_a(a)))

        a = a + self.scale_a * attn_1
        b = b + self.scale_b * attn_2

        # Bilinear interaction: product and sum, each pooled -> 2*dim_out
        prod = F.adaptive_avg_pool2d(a * b, (1, 1)).flatten(1)
        summ = F.adaptive_avg_pool2d(a + b, (1, 1)).flatten(1)
        return torch.cat([prod, summ], dim=1)  # (B, 2*dim_out)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttn+Global"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()

        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)

        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)

            if feat_a.shape[2:] != feat_b.shape[2:]:
                target = max(feat_a.shape[2], feat_b.shape[2])
                feat_a = F.interpolate(feat_a, size=(target, target), mode='bilinear', align_corners=False)
                feat_b = F.interpolate(feat_b, size=(target, target), mode='bilinear', align_corners=False)

            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]

        dim_out = 128
        self.spatial_fusion = SpatialCrossAttention(dim_a, dim_b, dim_out).to(self.device)

        self.global_proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False).to(self.device)
        self.global_proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False).to(self.device)

        # spatial_fusion: 2*dim_out ; global: 2*dim_out ; total = 4*dim_out
        total_dim = 4 * dim_out
        self.classifier = nn.Linear(total_dim, num_classes).to(self.device)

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

        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)

        if feat_a.shape[2:] != feat_b.shape[2:]:
            target = max(feat_a.shape[2], feat_b.shape[2])
            feat_a = F.interpolate(feat_a, size=(target, target), mode='bilinear', align_corners=False)
            feat_b = F.interpolate(feat_b, size=(target, target), mode='bilinear', align_corners=False)

        spatial_fused = self.spatial_fusion(feat_a, feat_b)  # (B, 2*dim_out)

        ga = F.adaptive_avg_pool2d(self.global_proj_a(feat_a), (1, 1)).flatten(1)
        gb = F.adaptive_avg_pool2d(self.global_proj_b(feat_b), (1, 1)).flatten(1)
        global_fused = torch.cat([ga, gb], dim=1)  # (B, 2*dim_out)

        fused = torch.cat([spatial_fused, global_fused], dim=1)  # (B, 4*dim_out)

        if is_probing: return fused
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