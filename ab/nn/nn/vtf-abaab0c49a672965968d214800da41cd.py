import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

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

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        dropout_prob = float(prm.get('dropout', 0.2))

        # Backbone A: ResNet18 (~11M params) - classic, robust features
        self.backbone_a = TorchVision("resnet18", in_channels=3).to(device)

        # Backbone B: EfficientNet-B0 (~4M params) - efficient, different family
        self.backbone_b = TorchVision("efficientnet_b0", in_channels=3).to(device)

        # Infer dimensions dynamically
        self.infer_dimensions(in_shape, out_shape[0], dropout_prob)

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes, dropout_prob):
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]

        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, dtype=torch.float32, device=self.device)
            fa = adaptive_pool_flatten(self.backbone_a(dummy))
            fb = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_a = fa.shape[1]
            dim_b = fb.shape[1]

        # Fusion: Concat + Dropout + Linear
        # Total input dim: dim_a + dim_b
        # Output dim: num_classes
        self.fusion = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(dim_a + dim_b, num_classes)
        ).to(self.device)

        # Initialize new modules
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._norm4d(x).to(self.device).float()
        fa = adaptive_pool_flatten(self.backbone_a(x))
        fb = adaptive_pool_flatten(self.backbone_b(x))
        fused = torch.cat([fa, fb], dim=1)
        return self.fusion(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        # Uniform SGD - matches the recipe of the strongest models
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=1e-4
        )
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)

        # Get total number of batches for warmup scheduling
        total_batches = len(train_data) if hasattr(train_data, '__len__') else 500
        warmup_batches = max(1, total_batches // 10)

        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)

                # Linear warmup: scale LR from 0 to full over warmup_batches
                if batch_idx < warmup_batches:
                    scale = (batch_idx + 1) / warmup_batches
                    for pg in self.optimizer.param_groups:
                        if 'initial_lr' not in pg:
                            pg['initial_lr'] = pg['lr']
                        pg['lr'] = pg['initial_lr'] * scale
                else:
                    for pg in self.optimizer.param_groups:
                        if 'initial_lr' not in pg:
                            pg['initial_lr'] = pg['lr']
                        pg['lr'] = pg['initial_lr']

                self.optimizer.zero_grad(set_to_none=True)

                with autocast("cuda", enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = self.criterion(outputs, labels)

                if not torch.isfinite(loss):
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                scaler.step(self.optimizer)
                scaler.update()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()