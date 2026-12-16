import torch
import torch.nn as nn
import numpy as np
import gc
import math
import torchvision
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
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 1 else x

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

# -------------------------------------------------
# Depthwise-separable Bottleneck (distinct from fractal blocks)
# -------------------------------------------------
class DWBottleneck(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout_prob=0.0):
        super().__init__()
        mid = max(out_ch // 4, 16)
        self.conv1 = nn.Conv2d(in_ch, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, kernel_size=3, stride=stride, padding=1, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.drop(out)
        out = out + identity
        return self.act(out)

class InputStream(nn.Module):
    """Lightweight multi-resolution stream on the RAW input (distinct from backbone-feature streams)."""
    def __init__(self, in_ch, dropout_prob):
        super().__init__()
        # 224 -> 112 -> 56 -> 28
        self.b1 = DWBottleneck(in_ch, 48, stride=2, dropout_prob=dropout_prob)
        self.b2 = DWBottleneck(48, 96, stride=2, dropout_prob=dropout_prob)
        self.b3 = DWBottleneck(96, 192, stride=2, dropout_prob=dropout_prob)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        return self.pool(x).flatten(1)

# -------------------------------------------------
# Gated Fusion Head
# -------------------------------------------------
class GatedFusion(nn.Module):
    def __init__(self, dim_a, dim_b, dim_c, hidden, num_classes, dropout_prob):
        super().__init__()
        self.hidden = hidden  # Store hidden dimension as an attribute
        self.pa = nn.Linear(dim_a, hidden)
        self.pb = nn.Linear(dim_b, hidden)
        self.pc = nn.Linear(dim_c, hidden)

        # Learned gate over the three projected features
        self.gate = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden * 3),
            nn.Sigmoid()
        )

        self.drop = nn.Dropout(p=dropout_prob)

        # Classification from gated features + raw concat residual
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, fa, fb, fc):
        h = self.hidden
        pa = self.pa(fa)
        pb = self.pb(fb)
        pc = self.pc(fc)
        stacked = torch.stack([pa, pb, pc], dim=1)  # (B, 3, H)
        g = self.gate(stacked.flatten(1)).view(-1, 3, h)
        gated = (stacked * g).flatten(1)             # (B, 3H)
        gated = self.drop(gated)
        return self.classifier(gated)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiRes_Pyramid_GatedFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))

        # Branch A: EfficientNet B3 (strong global features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Branch B: RegNet Y 400MF (complementary inductive bias)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Branch C: lightweight input-level stream (multi-resolution pyramid on raw input)
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.input_stream = InputStream(int(C), dropout_prob).to(device)

        self.hidden = 256
        self.infer_dimensions(in_shape, out_shape[0], dropout_prob)
        self._scaler = make_scaler(enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            fa = adaptive_pool_flatten(self.backbone_a(dummy))
            fb = adaptive_pool_flatten(self.backbone_b(dummy))
            fc = self.input_stream(dummy)
            dim_a, dim_b, dim_c = fa.shape[1], fb.shape[1], fc.shape[1]
        self.fusion = GatedFusion(dim_a, dim_b, dim_c, self.hidden, num_classes, dropout_prob).to(self.device)
        self.train()

    def _init_params(self):
        for m in self.input_stream.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        fa = adaptive_pool_flatten(self.backbone_a(x))
        fb = adaptive_pool_flatten(self.backbone_b(x))
        fc = self.input_stream(x)
        return self.fusion(fa, fb, fc)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        lr = float(prm['lr'])
        momentum = float(prm['momentum'])

        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters())
        params_c = list(self.input_stream.parameters())
        params_head = list(self.fusion.parameters())

        param_groups = [
            {"params": params_a, "lr": lr * 0.05},
            {"params": params_b, "lr": lr * 0.1},
            {"params": params_c, "lr": lr},
            {"params": params_head, "lr": lr * 2.0},
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4,
        )
        self._scaler = make_scaler(enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler

        # Cosine LR decay across the single epoch
        loader = train_data
        n_batches = len(loader) if hasattr(loader, '__len__') else None
        base_lrs = [g['lr'] for g in self.optimizer.param_groups]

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

                # Cosine schedule within the single epoch
                if n_batches and n_batches > 1:
                    t = batch_idx / max(n_batches - 1, 1)
                    scale = 0.5 * (1.0 + math.cos(math.pi * t))
                    for g, base in zip(self.optimizer.param_groups, base_lrs):
                        g['lr'] = base * scale
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()