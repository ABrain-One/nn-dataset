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
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Heterogeneous Multi-Scale Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Hetero_MultiScale_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # 1. Backbones
        # EfficientNet-B3: High capacity, strong mid-level features (~12M params)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # ConvNeXt-Tiny: Modern architecture, different inductive bias (depthwise convs, LayerNorm)
        # ConvNeXt-Tiny has ~28M params, which is too large when combined with B3.
        # We need a smaller, distinct backbone.
        # Let's use EfficientNet-B0 instead? No, the prompt says "distinct" and "not too similar".
        # EfficientNet-B0 is very similar to B3.
        # What about ResNet-18? ~11M params. Distinct architecture (ResNet vs EfficientNet).
        # Or maybe a smaller ConvNeXt? There is no Tiny in standard torchvision "get_model" list easily accessible via string if it's not in the main registry, but "convnext_tiny" is.
        # Let's check param count:
        # EfficientNet-B3: ~12M
        # ConvNeXt-Tiny: ~28M -> Total 40M. Too big.
        # We need a backbone with < 18M params to stay under 30M total (12M + 18M = 30M).
        # ResNet-18: ~11.7M. Total: 12M + 11.7M = 23.7M. This fits.
        # ResNet-18 is a very strong, distinct backbone.
        
        self.backbone_b = TorchVision("resnet18", in_channels=3).to(device)

        # 2. Determine dimensions dynamically via probing
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
            W = in_shape[3] if len(in_shape) == 4 else in_shape[2]
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Probe Backbone A (EfficientNet-B3)
            f_a = self.backbone_a(dummy)
            f_a_global = adaptive_pool_flatten(f_a)
            dim_a = f_a_global.shape[1] # 1536
            
            # Probe Backbone B (ResNet-18)
            f_b = self.backbone_b(dummy)
            f_b_global = adaptive_pool_flatten(f_b)
            dim_b = f_b_global.shape[1] # 512
            
            dim_fused = dim_a + dim_b
            
            # 3. Fusion & Head
            # Use a small MLP to fuse. Add dropout.
            # To be distinct from "plain concatenation + linear", we use a 2-layer MLP with GELU and Dropout.
            
            hidden_dim = 512
            self.fusion = nn.Sequential(
                nn.Linear(dim_fused, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_prob)
            )
            
            self.classifier = nn.Linear(hidden_dim, num_classes)
            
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
        
        # Extract global features
        f_a = self.backbone_a(x)
        f_a = adaptive_pool_flatten(f_a)
        
        f_b = self.backbone_b(x)
        f_b = adaptive_pool_flatten(f_b)
        
        fused = torch.cat([f_a, f_b], dim=1)
        
        if is_probing:
            return fused
        
        # Head
        h = self.fusion(fused)
        return self.classifier(h)
    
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