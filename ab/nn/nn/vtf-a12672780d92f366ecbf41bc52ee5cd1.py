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
# Net (ConvNeXt-Base + EfficientNet-B2 Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))
        
        # Backbones
        # ConvNeXt-Base: ~89M params (too big? No, wait. ConvNeXt-Base is ~89M. 
        # Let's check params.
        # ConvNeXt-Tiny: 28M. 
        # ConvNeXt-Base: 89M.
        # EfficientNet-B2: 9M.
        # EfficientNet-B3: 16M.
        # Total limit: 30M.
        # Previous attempt: ConvNeXt-Tiny (28M) + EfficientNet-B3 (16M) = 44M. Failed.
        
        # We need smaller backbones.
        # Option A: ConvNeXt-Tiny (28M) + ResNet-18 (11M) = 39M. Still too big.
        # Option B: ConvNeXt-Tiny (28M) + EfficientNet-B0 (5M) = 33M. Still too big.
        # Option C: ResNet-50 (25M) + EfficientNet-B0 (5M) = 30M. Borderline.
        # Option D: ResNet-34 (21M) + EfficientNet-B0 (5M) = 26M. Safe.
        # Option E: ResNet-18 (11M) + EfficientNet-B0 (5M) = 16M. Very safe.
        # Option F: ResNet-50 (25M) + ResNet-18 (11M) = 36M. Too big.
        
        # Let's try to maximize quality within 30M.
        # The "Model to Improve" was EfficientNet-B3 (16M) + EfficientNet-B1 (6M) = 22M.
        # It got 97.07%.
        
        # Can we do better with a different combo?
        # ConvNeXt-Tiny is very strong. But 28M leaves only 2M for the second backbone.
        # EfficientNet-B0 is 5M. 28+5=33M. Too big.
        # What about just ONE backbone?
        # ConvNeXt-Tiny (28M) + Head.
        # EfficientNet-B3 (16M) + Head.
        
        # The prompt says "strongest CIFAR-10 image classifiers... built on torchvision backbones".
        # The "Model to Improve" uses TWO branches.
        # Maybe a single strong backbone is better?
        # ConvNeXt-Tiny is often stronger than EfficientNet-B3 on ImageNet.
        # But the "Model to Improve" uses B3 and B1.
        
        # Let's look at the parameter budget again. 30M.
        # If I use ConvNeXt-Tiny (28M), I have 2M for the head.
        # If I use EfficientNet-B3 (16M), I have 14M for the head/second backbone.
        
        # Let's try a single backbone approach with a very strong one.
        # Swin-V2? No, not in torchvision standard weights easily?
        # Let's stick to standard torchvision.
        
        # What if I use EfficientNet-B3 (16M) and a small ResNet-18 (11M)?
        # 16 + 11 = 27M.
        # This is close to the "Model to Improve" (B3+B1=22M).
        # But ResNet-18 is weaker than EfficientNet-B1?
        # EfficientNet-B1 is 6M. ResNet-18 is 11M.
        # EfficientNet-B1 has better accuracy per parameter.
        
        # Let's try EfficientNet-B3 (16M) + EfficientNet-B0 (5M) = 21M.
        # This is smaller than the model to improve (22M).
        # Is it stronger?
        # B3 is strong. B0 is weak.
        # The model to improve used B3 and B1.
        # Maybe B3 and B2?
        # B3 (16M) + B2 (9M) = 25M.
        # This is a stronger combination than B3+B1.
        # B2 is better than B1.
        # So B3 + B2 should be better than B3 + B1.
        # And it fits in 30M (25M).
        
        # Let's go with EfficientNet-B3 and EfficientNet-B2.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b2", in_channels=3).to(device)
        
        # Determine feature dimensions dynamically
        # EfficientNet-B3 features output: 1536
        # EfficientNet-B2 features output: 1408
        # Total: 1536 + 1408 = 2944
        
        # Use a dummy forward pass to get exact dims
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        dummy = torch.zeros(1, C, 224, 224).to(device)
        with torch.no_grad():
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
        
        # Fusion Head:
        # 1. Concatenate features
        # 2. Project to common dimension (512)
        # 3. MLP with Dropout
        # 4. Classifier
        hidden_dim = 512
        self.head = nn.Sequential(
            nn.Linear(dim_a + dim_b, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim // 2, out_shape[0])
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
        
        fused = torch.cat([f_a, f_b], dim=1)
        
        return self.head(fused)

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