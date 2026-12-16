import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
import math
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Robust loading of torchvision models
        # Handle different torchvision versions (get_model vs direct class)
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            # Fallback for older versions
            model_class = getattr(torchvision.models, model)
            self.m = model_class(pretrained=True)
            
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                # Skip auxiliary classifiers if present
                if "aux" in name.lower(): 
                    continue
                layers.append(module)
            
            # Remove the final classification head (last layer)
            if truncate > 0:
                self.m = nn.Sequential(*(layers[:-truncate] if truncate < len(layers) else layers))
            else:
                self.m = nn.Sequential(*layers)
        else:
            # If not unwrapping, we might need to manually remove head depending on structure
            # But for EfficientNet, we usually want to keep the feature extractor.
            # The standard EfficientNet structure in torchvision ends with a classifier.
            # We assume unwrap=True is the intended path for feature extraction.
            self.m.head = nn.Identity() if hasattr(self.m, 'head') else self.m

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
# AMP / Hyperparams
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Dual EfficientNet + Spatial Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # --- Backbones (Diversity: EfficientNet-B3 and EfficientNet-B1) ---
        # EfficientNet-B3: Strong global context, larger receptive field.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # EfficientNet-B1: Smaller, different depth/width, complementary features.
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # --- Feature Dimensions ---
        # EfficientNet-B3 features output: 1536
        dim_a = 1536
        # EfficientNet-B1 features output: 1280
        dim_b = 1280
        
        # --- Fusion Head (Spatial Attention + MLP with Dropout) ---
        # We project both to a common dimension (512) to facilitate interaction.
        # Then we use a simple MLP fusion with dropout.
        
        # Projection layers
        self.proj_a = nn.Linear(dim_a, 512)
        self.proj_b = nn.Linear(dim_b, 512)
        
        # Attention mechanism (Simple SE-like on the concatenated features)
        # Input: 1024 (512+512)
        # Squeeze: 128
        # Excite: 1024
        self.squeeze = nn.Linear(1024, 128)
        self.excite = nn.Sequential(
            nn.Linear(128, 1024),
            nn.Sigmoid()
        )
        
        # Final Classifier
        # Input: 1024 (fused features)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(256, out_shape[0])
        )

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
        
        # Project to common dimension
        f_a_proj = self.proj_a(f_a)
        f_b_proj = self.proj_b(f_b)
        
        # Concatenate
        fused = torch.cat([f_a_proj, f_b_proj], dim=1)
        
        # Apply Attention
        squeezed = self.squeeze(fused)
        excitation = self.excite(squeezed)
        fused = fused * excitation
        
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

        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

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

        if self._scheduler is None:
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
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
