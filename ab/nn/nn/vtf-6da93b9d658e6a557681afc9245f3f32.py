import torch
import torch.nn as nn
import torch.nn.functional as F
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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Multi-Scale Spatial Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_Spatial_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones
        # EfficientNet-B3: High capacity, strong features
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        # EfficientNet-B1: Lower capacity, potentially complementary features
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        # We extract features from the final stage (14x14) of both backbones.
        # EfficientNet-B3 final feature map: (B, 1536, 14, 14)
        # EfficientNet-B1 final feature map: (B, 1280, 14, 14)
        
        # Fusion Strategy:
        # 1. Project both to a common channel dimension (e.g., 512)
        # 2. Concatenate spatially? No, they are same size. 
        # 3. Use a lightweight spatial fusion block (Conv 1x1 + BN + GELU) to mix features.
        # 4. Pool to global vector.
        # 5. Classifier with Dropout.

        # Dimensions
        dim_a = 1536
        dim_b = 1280
        fused_dim = 512
        
        # Projectors
        self.proj_a = nn.Conv2d(dim_a, fused_dim, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, fused_dim, kernel_size=1, bias=False)
        
        # Fusion Block (Spatial)
        # Concatenate -> 1024 channels
        # Reduce to 512
        self.fusion_conv = nn.Conv2d(fused_dim * 2, fused_dim, kernel_size=3, padding=1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(fused_dim)
        self.fusion_act = nn.GELU()
        
        # Head
        self.head_dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(fused_dim, out_shape[0])

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f'Expected 4D/5D input, got {tuple(x.shape)}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        # Extract final feature maps
        # Note: TorchVision wrapper with truncate=1 removes the classifier, 
        # so output is the final feature map (B, C, H, W)
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)

        # Ensure spatial dimensions are compatible (they should be 14x14 for both)
        # If not, interpolate to match
        if f_a.shape[-2:] != f_b.shape[-2:]:
            f_b = F.interpolate(f_b, size=f_a.shape[-2:], mode='bilinear', align_corners=False)

        # Project to common dimension
        h_a = self.proj_a(f_a)
        h_b = self.proj_b(f_b)

        # Concatenate
        h_cat = torch.cat([h_a, h_b], dim=1)

        # Spatial Fusion
        h_fused = self.fusion_conv(h_cat)
        h_fused = self.fusion_bn(h_fused)
        h_fused = self.fusion_act(h_fused)

        # Global Pool
        g_fused = adaptive_pool_flatten(h_fused)

        # Head
        g_fused = self.head_dropout(g_fused)
        return self.classifier(g_fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P13 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P4 B (record + recipe) this gives exactly its two groups.
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

        # Ensure no overlap
        backbone_ids = {id(p) for p in backbone_params}
        new_params = [p for p in new_params if id(p) not in backbone_ids]

        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': base_lr},
                {'params': new_params, 'lr': base_lr * 5.0}
            ],
            momentum=momentum,
            weight_decay=1e-4
        )

        self._scaler = make_scaler(enabled=self.use_amp)
        self._scheduler = None
        self._global_step = 0

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)

        # Initialize scheduler on first epoch
        if self._scheduler is None:
            # Estimate steps per epoch. CIFAR-10 has 50k images, batch 32 -> ~1563 steps.
            # We assume the total number of epochs is defined by the module-level constant TOTAL_EPOCHS.
            # If the actual run is longer, the LR will hit 0. If shorter, it stays higher.
            # This is a trade-off required by the fixed TOTAL_EPOCHS definition.

            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                # Cosine decay
                if current_step >= total_steps:
                    return 0.0
                progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                import math
                return 0.5 * (1.0 + math.cos(math.pi * progress))

            self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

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

                self._scheduler.step()
                self._global_step += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 1
