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
# Net (Single Backbone + Spatial Attention Refinement)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Single_Backbone_Spatial_Attention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Load EfficientNet-B3 (strongest single backbone)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # EfficientNet-B3 output: 1536 channels, spatial 7x7 (for 224x224 input)
        # For 256x256 input, spatial size will be ~8x8 or 9x9 depending on padding/stride
        # We will probe to get exact spatial dims
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            H = in_shape[2] if len(in_shape)==4 else in_shape[1]
            W = in_shape[3] if len(in_shape)==4 else in_shape[2]
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Probe backbone to get feature map shape
            feat = self.backbone_a(dummy)
            # feat shape: (1, 1536, H_out, W_out)
            B, C_out, H_out, W_out = feat.shape
            
            # Define the refinement module
            # 1. Project 1536 -> 256
            self.proj = nn.Conv2d(C_out, 256, kernel_size=1)
            
            # 2. Spatial Attention Module (SE-like but spatial)
            # We use a small MLP on the spatially averaged features to generate spatial weights
            # Or simpler: just a 3x3 conv to refine local context, then global pool
            # Let's try a lightweight refinement:
            # Conv 3x3 (256->256) -> BN -> GELU -> Conv 3x3 (256->256) -> BN -> GELU
            self.refine = nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU()
            )
            
            # 3. Classifier Head with Dropout
            # We combine the original global feature (1536) with the refined feature (256)
            # Total dim: 1536 + 256 = 1792
            self.classifier = nn.Sequential(
                nn.Dropout(dropout_prob),
                nn.Linear(C_out + 256, num_classes)
            )
            
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get features from backbone
        feat = self.backbone_a(x)
        
        # Original global feature
        f_global = adaptive_pool_flatten(feat)
        
        # Refined feature
        # Project to 256 channels
        h = self.proj(feat)
        # Refine with conv layers
        h = self.refine(h)
        # Global pool the refined feature
        f_refined = adaptive_pool_flatten(h)
        
        if is_probing:
            return torch.cat([f_global, f_refined], dim=1)
        
        # Combine
        fused = torch.cat([f_global, f_refined], dim=1)
        
        return self.classifier(fused)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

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