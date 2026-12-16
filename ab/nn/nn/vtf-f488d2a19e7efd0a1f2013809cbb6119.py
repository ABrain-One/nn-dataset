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
    return x.flatten(1) if x.ndim > 4 else x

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
# New Architecture Components: Dual-Backbone Multi-Scale Fusion with SE Attention
# -------------------------------------------------

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        z = x.mean(dim=(2, 3))  # (B, C)
        z = torch.relu(self.fc1(z))
        z = torch.sigmoid(self.fc2(z))  # (B, C)
        return x * z.view(b, c, 1, 1)

class DualScaleFusionHead(nn.Module):
    """
    Fuses multi-scale features from TWO backbones (EfficientNet-B3 and RegNet-Y-400MF).
    For each backbone, extracts 3 stages (mid, deep, final), applies SE attention,
    projects to a common dimension, and fuses via learnable weighted sum.
    Then a deep MLP head with BatchNorm and Dropout.
    """
    def __init__(self, dims_a, dims_b, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.n_a = len(dims_a)
        self.n_b = len(dims_b)
        total_stages = self.n_a + self.n_b

        # Projectors for EfficientNet-B3 stages
        self.proj_a = nn.ModuleList()
        self.se_a = nn.ModuleList()
        for dim in dims_a:
            self.proj_a.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.se_a.append(SEBlock(out_dim))

        # Projectors for RegNet-Y-400MF stages
        self.proj_b = nn.ModuleList()
        self.se_b = nn.ModuleList()
        for dim in dims_b:
            self.proj_b.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.se_b.append(SEBlock(out_dim))

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Learnable gating weights over all stages
        self.gate = nn.Parameter(torch.zeros(total_stages))

        # Deep MLP head
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, maps_a, maps_b):
        """
        maps_a: List of (B, C_i, H_i, W_i) from EfficientNet-B3
        maps_b: List of (B, C_j, H_j, W_j) from RegNet-Y-400MF
        """
        # Target spatial size: use the smallest spatial dimension among all maps
        all_maps = maps_a + maps_b
        min_h = min(m.shape[2] for m in all_maps)
        min_w = min(m.shape[3] for m in all_maps)

        processed = []

        # Process EfficientNet-B3 stages
        for i, fm in enumerate(maps_a):
            if fm.shape[2] != min_h or fm.shape[3] != min_w:
                fm = nn.functional.interpolate(fm, size=(min_h, min_w), mode='bilinear', align_corners=False)
            proj = self.proj_a[i](fm)
            attended = self.se_a[i](proj)
            processed.append(attended)

        # Process RegNet-Y-400MF stages
        for j, fm in enumerate(maps_b):
            if fm.shape[2] != min_h or fm.shape[3] != min_w:
                fm = nn.functional.interpolate(fm, size=(min_h, min_w), mode='bilinear', align_corners=False)
            proj = self.proj_b[j](fm)
            attended = self.se_b[j](proj)
            processed.append(attended)

        # Stack: (N, B, C, H, W)
        stacked = torch.stack(processed, dim=0)

        # Gating weights
        weights = torch.softmax(self.gate, dim=0)  # (N,)
        fused = torch.einsum('n,nbchw->bchw', weights, stacked)

        # Pool
        pooled = self.pool(fused).flatten(1)  # (B, out_dim)

        return self.head(pooled)

# -------------------------------------------------
# Net (Dual-Backbone Multi-Scale SE Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbone A: EfficientNet-B3 ---
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])

        # --- Backbone B: RegNet-Y-400MF ---
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        # RegNet-Y-400MF structure: stem, stages, head
        # We remove the head to get feature maps
        self.backbone_b = nn.Sequential(*list(self.backbone_b.children())[:-1])

        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _extract_efficientnet_stages(self, x, target_indices):
        """Extract features at specific indices from EfficientNet-B3."""
        features = []
        h = x
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices:
                features.append(h)
        return features

    def _extract_regnet_stages(self, x, target_indices):
        """Extract features at specific indices from RegNet-Y-400MF."""
        features = []
        h = x
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices:
                features.append(h)
        return features

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            if len(in_shape) == 4:
                C, H, W = in_shape[1], in_shape[2], in_shape[3]
            elif len(in_shape) == 3:
                C, H, W = in_shape[0], in_shape[1], in_shape[2]
            else:
                C, H, W = 3, 224, 224

            dummy = torch.zeros(1, C, H, W).to(self.device)

            # EfficientNet-B3 stage indices: 4 (stage1), 8 (stage2), 15 (stage3), 22 (stage4)
            # We use stages 2, 3, 4 (indices 8, 15, 22) for better semantic content
            eff_indices = [8, 15, 22]
            eff_features = self._extract_efficientnet_stages(dummy, eff_indices)
            if not eff_features:
                eff_features = [dummy]

            # RegNet-Y-400MF: probe to find stage boundaries
            # RegNet-Y-400MF has 4 stages. Let's probe all layers and pick 3 representative ones.
            reg_features = []
            h = dummy
            for i, layer in enumerate(self.backbone_b):
                h = layer(h)
                reg_features.append(h)
            # Pick 3 stages: roughly at 1/4, 2/4, 3/4 of the depth
            n_layers = len(reg_features)
            reg_indices = [max(0, n_layers // 4), max(1, n_layers // 2), max(2, 3 * n_layers // 4)]
            reg_features = [reg_features[i] for i in reg_indices]
            if not reg_features:
                reg_features = [dummy]

            dims_a = [f.shape[1] for f in eff_features]
            dims_b = [f.shape[1] for f in reg_features]

            out_dim = 256

            self.fusion_head = DualScaleFusionHead(
                dims_a=dims_a,
                dims_b=dims_b,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
            )

            # Store indices for forward
            self.eff_indices = eff_indices
            self.reg_indices = reg_indices

        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        # Extract EfficientNet-B3 stages
        maps_a = self._extract_efficientnet_stages(x, self.eff_indices)
        if not maps_a:
            maps_a = [x]

        # Extract RegNet-Y-400MF stages
        maps_b = self._extract_regnet_stages(x, self.reg_indices)
        if not maps_b:
            maps_b = [x]

        if is_probing:
            return adaptive_pool_flatten(maps_a[-1])

        return self.fusion_head(maps_a, maps_b)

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