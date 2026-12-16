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
# Net (EfficientNet-B3 + EfficientNet-B1 + Lightweight CNN Stream + Gated Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # --- Backbones ---
        # Backbone A: EfficientNet-B3 (Strong global features, ~16.7M params)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: EfficientNet-B1 (Complementary features, ~4.7M params)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # --- Lightweight CNN Stream (Fractal-like but simpler, from input) ---
        # This stream processes the raw 256x256 input to capture high-frequency details 
        # that might be lost in the downsampling of the heavy backbones.
        # It uses a simple sequence of conv blocks with max pooling.
        # Input: 3 channels.
        # Output: 128 channels, small spatial size (e.g., 8x8 or 16x16).
        # We will flatten this.
        
        # Block 1: 3 -> 32, 3x3, stride 2
        # Block 2: 32 -> 64, 3x3, stride 2
        # Block 3: 64 -> 128, 3x3, stride 2
        # Total downsampling: 8x. 256/8 = 32x32.
        # Wait, 256 input.
        # Conv stride 2 -> 128
        # Conv stride 2 -> 64
        # Conv stride 2 -> 32
        # So output is 128x32x32. Flattened: 128 * 32 * 32 = 131072. Too big.
        
        # Let's use larger strides or more pooling to reduce spatial size.
        # Or just pool to 1x1 at the end.
        # Let's design a small CNN that outputs a vector.
        # 3 -> 64 (stride 2) -> 32
        # 64 -> 128 (stride 2) -> 16
        # 128 -> 256 (stride 2) -> 8
        # 256 -> 512 (stride 2) -> 4
        # Pool to 1x1.
        # Output dim: 512.
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        ).to(device)
        
        # --- Dimension Inference ---
        # EfficientNet-B3 features output: 1536
        # EfficientNet-B1 features output: 1280
        # CNN Stream output: 512
        # Total: 1536 + 1280 + 512 = 3328
        
        # --- Fusion Head ---
        # We use a gated fusion mechanism.
        # Project each stream to a common dimension (e.g., 512).
        # Then combine them with a gating mechanism (SE-like or simple MLP).
        
        self.proj_a = nn.Linear(1536, 512)
        self.proj_b = nn.Linear(1280, 512)
        self.proj_c = nn.Identity() # Already 512
        
        # Gating:
        # Input: 1536 (512*3)
        # Squeeze: 256
        # Excite: 1536
        self.gate = nn.Sequential(
            nn.Linear(1536, 256),
            nn.GELU(),
            nn.Linear(256, 1536),
            nn.Sigmoid()
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(1536, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        ).to(device)

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get features from both backbones
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # Get features from lightweight CNN
        f_c = self.features(x)
        
        # Project to common dimension
        f_a_proj = self.proj_a(f_a)
        f_b_proj = self.proj_b(f_b)
        f_c_proj = self.proj_c(f_c)
        
        # Concatenate
        fused = torch.cat([f_a_proj, f_b_proj, f_c_proj], dim=1)
        
        # Apply Gating
        gate = self.gate(fused)
        fused = fused * gate
        
        # Classify
        out = self.classifier(fused)
        return out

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
