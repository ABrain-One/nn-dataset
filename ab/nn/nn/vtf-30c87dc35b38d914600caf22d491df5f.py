import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper for TorchVision backbones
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
    return x.flatten(1) if x.ndim > 2 else x


# -------------------------------------------------
# Lightweight multi-scale auxiliary stream
# -------------------------------------------------
class MultiScaleStream(nn.Module):
    """
    A small auxiliary CNN that extracts low/mid-level features from raw input.
    Uses parallel 3x3 and 5x5 convolutions with batch norm and GELU.
    """
    def __init__(self, in_channels, out_channels, dropout_prob=0.2):
        super().__init__()
        # Branch 1: 3x3 conv
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        # Branch 2: 5x5 conv (dilated to keep spatial size)
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        # Fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        fused = torch.cat([b3, b5], dim=1)
        out = self.fuse(fused)
        out = self.pool(out).flatten(1)
        out = self.dropout(out)
        return out


# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}


# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_p = float(prm.get('dropout', 0.2))
        self.label_smoothing = 0.1
        self.base_lr = float(prm.get('lr', 0.1))

        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]

        # Backbone A: EfficientNet-B3 (~11.9M)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=in_ch).to(device)

        # Backbone B: RegNetY-800MF (~6.4M)
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=in_ch).to(device)

        # Auxiliary multi-scale stream: 3 -> 64 channels
        self.aux_stream = MultiScaleStream(in_ch, 64, self.dropout_p).to(device)

        # Infer dimensions dynamically
        self.infer_dimensions(in_shape, out_shape[0])

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes):
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]

        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, device=self.device)
            fa = adaptive_pool_flatten(self.backbone_a(dummy))
            fb = adaptive_pool_flatten(self.backbone_b(dummy))
            faux = self.aux_stream(dummy)

            dim_total = fa.shape[1] + fb.shape[1] + faux.shape[1]

        # Fusion head: two-layer MLP with dropout
        self.head = nn.Sequential(
            nn.Linear(dim_total, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, num_classes)
        ).to(self.device)

        # Initialize head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()

        fa = adaptive_pool_flatten(self.backbone_a(x))
        fb = adaptive_pool_flatten(self.backbone_b(x))
        faux = self.aux_stream(x)

        fused = torch.cat([fa, fb, faux], dim=1)
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing).to(self.device)
        self.base_lr = float(prm['lr'])

        # Per-part learning rates
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        aux_params = list(self.aux_stream.parameters())
        head_params = list(self.head.parameters())

        backbone_ids = {id(p) for p in backbone_params}
        aux_ids = {id(p) for p in aux_params}
        head_params_filtered = [p for p in head_params if id(p) not in backbone_ids and id(p) not in aux_ids]
        aux_params_filtered = [p for p in aux_params if id(p) not in backbone_ids]

        base_lr = self.base_lr
        param_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.05, 'base_lr': base_lr * 0.05},
            {'params': aux_params_filtered, 'lr': base_lr * 0.5, 'base_lr': base_lr * 0.5},
            {'params': head_params_filtered, 'lr': base_lr, 'base_lr': base_lr},
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4,
            nesterov=True
        )

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)

        # Count total batches for scheduling
        total_batches = len(train_data)
        warmup_steps = max(1, int(total_batches * 0.05))

        for batch_idx, (inputs, labels) in enumerate(train_iter):
            inputs = inputs.to(self.device).float()
            labels = labels.to(self.device)

            # Cosine warmup + cosine decay schedule
            if batch_idx < warmup_steps:
                scale = (batch_idx + 1) / warmup_steps
            else:
                progress = (batch_idx - warmup_steps) / max(1, total_batches - warmup_steps)
                scale = 0.5 * (1.0 + np.cos(np.pi * progress))

            # Update learning rates using stored base_lr in each group
            for group in self.optimizer.param_groups:
                group['lr'] = group['base_lr'] * scale

            self.optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=self.use_amp):
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            scaler.step(self.optimizer)
            scaler.update()

        del train_iter
        gc.collect()