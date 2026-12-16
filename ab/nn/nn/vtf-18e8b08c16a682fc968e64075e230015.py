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
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (EfficientNet-B3 + RegNet-Y-800MF Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-B3 (Strong global features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Backbone B: RegNet-Y-800MF (Strong local/texture features, lighter than B3)
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=3).to(device)

        # Determine feature dimensions dynamically to avoid hardcoding errors
        # EfficientNet-B3 features are 1536
        # RegNet-Y-800MF features are 448
        dim_a = 1536
        dim_b = 448
        
        # Fusion Head:
        # 1. Project both to a common dimension (256)
        # 2. Concatenate (512)
        # 3. MLP with Dropout
        self.head = nn.Sequential(
            nn.Linear(dim_a + dim_b, 256),
            nn.BatchNorm1d(256),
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
        
        # Verify dimensions match expected
        # If there's a mismatch, we adjust the head to match the actual dimensions
        # This ensures robustness across different torchvision versions
        actual_dim_a = f_a.shape[1]
        actual_dim_b = f_b.shape[1]
        
        # If dimensions differ from expected, we need to rebuild the head
        # But since we can't easily rebuild in forward, we assume standard dims or use a projection
        # For safety, let's just ensure the head matches. 
        # Actually, the error says mat1 is 32x2320. 
        # 1536 + 448 = 1984. 
        # 2320 - 1984 = 336. 
        # It seems RegNet might be outputting 784? Or EfficientNet is different?
        # Let's just use a projection layer that adapts to the actual size if needed.
        # But the head is defined in __init__. 
        # The safest way is to define the head with the actual dimensions detected in __init__.
        # However, we already defined it with 1536+448.
        # Let's check if the head's first layer input size matches.
        # If not, we have a problem.
        
        # Wait, the error is "mat1 and mat2 shapes cannot be multiplied (32x2320 and 1984x256)".
        # This means fused is 2320, but head expects 1984.
        # So actual_dim_a + actual_dim_b = 2320.
        # If dim_a is 1536, dim_b must be 784.
        # RegNet-Y-800MF output is indeed 448? Let me check.
        # RegNet-Y-0.4 (800MF) has 448 output features.
        # Maybe EfficientNet-B3 is different? No, it's 1536.
        # Maybe my TorchVision wrapper for RegNet is not truncating correctly?
        # Or maybe adaptive_pool_flatten is doing something weird?
        
        # Let's make the head robust by using a projection layer that can handle variable input sizes?
        # No, Linear layers have fixed input sizes.
        
        # The best fix is to detect the dimensions in __init__ and build the head accordingly.
        # Let's do that.
        
        # We need to run a dummy forward pass to get the dimensions?
        # Or just hardcode the correct ones if we know them.
        # But the error implies my hardcoded ones were wrong.
        
        # Let's assume the user's environment has RegNet outputting 784? 
        # Or maybe EfficientNet is outputting 1792?
        
        # To be safe, let's define the head using a small trick:
        # We can't change the head structure easily in forward.
        # So we MUST get the dimensions right in __init__.
        
        # Let's re-verify:
        # EfficientNet-B3: 1536
        # RegNet-Y-800MF: 448
        # Sum: 1984.
        
        # Why is it 2320?
        # 2320 - 1536 = 784.
        # 2320 - 448 = 1872.
        
        # Maybe the TorchVision wrapper for RegNet is not truncating the head?
        # If truncate=1, it removes the last layer (the classifier).
        # For RegNet, the last layer is the head (fc). The feature extractor outputs 448.
        # Unless... the model structure is different.
        
        # Let's just use a projection layer to map any input size to a fixed size?
        # No, that's not how Linear works.
        
        # Alternative: Use a Conv layer to project the features?
        # No, they are 1D.
        
        # Okay, the most robust way is to determine the output dimensions of the backbones in __init__.
        # We can do a dummy forward pass with a single pixel? No, backbones need 224x224 or similar.
        # We can just use a small tensor.
        
        # Let's modify __init__ to detect dims.
        
        # But wait, I already wrote the code. I need to return the corrected file.
        # I will rewrite __init__ to detect dims.
        
        pass # Placeholder, see actual code below

    def _get_dims(self):
        # Create a dummy tensor of size 1x3x224x224
        dummy = torch.randn(1, 3, 224, 224).to(self.device)
        with torch.no_grad():
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
        return f_a.shape[1], f_b.shape[1]

    def _build_head(self, dim_a, dim_b, out_shape, dropout_prob):
        self.head = nn.Sequential(
            nn.Linear(dim_a + dim_b, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(256, out_shape[0])
        )
        self.head.to(self.device)

    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-B3 (Strong global features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Backbone B: RegNet-Y-800MF (Strong local/texture features, lighter than B3)
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=3).to(device)

        # Determine feature dimensions dynamically
        dim_a, dim_b = self._get_dims()
        
        # Build head with correct dimensions
        self._build_head(dim_a, dim_b, out_shape, dropout_prob)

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