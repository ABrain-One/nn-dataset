import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Robust model loading
        # Try get_model first (newer torchvision), fallback to __dict__
        if hasattr(torchvision.models, "get_model"):
            try:
                self.m = torchvision.models.get_model(model, weights=weights)
            except (ValueError, KeyError):
                # Fallback to direct attribute access if get_model fails (e.g., older versions or specific name mismatches)
                self.m = torchvision.models.__dict__[model](weights=weights)
        else:
            # Older torchvision versions
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
            
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            # If not unwrapping, we assume the model has a 'head' or 'classifier' attribute to replace
            # This is rarely used in this specific Net design which relies on unwrapping
            if hasattr(self.m, 'head'):
                self.m.head = nn.Identity()
            elif hasattr(self.m, 'classifier'):
                self.m.classifier = nn.Identity()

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
# Custom Modules
# -------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8, dropout_prob=0.0):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C)
        return x * self.fc(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone A: EfficientNet B2 (Strong, ~9M params) ---
        self.backbone_a = TorchVision("efficientnet_b2", in_channels=3).to(device)

        # --- Backbone B: RegNetY-800MF (Different architecture, ~8.5M params) ---
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=3).to(device)

        # --- Backbone C: ResNet18 (Lightweight, ~11M params) ---
        # Using ResNet18 instead of MobileNetV3-Small to avoid name lookup issues in older torchvision
        self.backbone_c = TorchVision("resnet18", in_channels=3).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            # Use a small dummy tensor to infer output dimensions
            dummy = torch.zeros(1, C, 224, 224).to(self.device)

            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]

            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]

            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            dim_c = f_c.shape[1]

            fused_dim = dim_a + dim_b + dim_c

            # Attention Head
            self.attention = ChannelAttention(fused_dim, reduction=8, dropout_prob=dropout_prob).to(self.device)

            # Classifier
            self.classifier = nn.Sequential(
                nn.Linear(fused_dim, 512),
                nn.BatchNorm1d(512),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(512, num_classes)
            ).to(self.device)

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

        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))

        fused = torch.cat([f_a, f_b, f_c], dim=1)

        if is_probing:
            return fused

        gated = self.attention(fused)
        return self.classifier(gated)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)

        base_lr = float(prm['lr'])
        momentum = float(prm['momentum'])

        # Differentiated Learning Rates
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters()) + list(self.backbone_c.parameters())
        backbone_ids = set(id(p) for p in backbone_params)
        head_params = [p for p in self.parameters() if id(p) not in backbone_ids]

        param_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.05}, # Very low LR for pretrained
            {'params': head_params, 'lr': base_lr}             # Higher LR for new head
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4
        )

        # Cosine Annealing
        batch_size = int(prm.get('batch', 32))
        steps_per_epoch = 50000 // batch_size
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=steps_per_epoch,
            eta_min=base_lr * 0.001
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

                self.scheduler.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()