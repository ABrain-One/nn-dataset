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
    return x.flatten(1) if x.ndim > 3 else x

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
# Custom Modules
# -------------------------------------------------
class FusionHead(nn.Module):
    """
    A more expressive head that uses a small MLP to fuse features.
    Input: (B, D)
    Output: (B, num_classes)
    """
    def __init__(self, dim_in, num_classes, dropout_prob=0.0):
        super().__init__()
        hidden_dim = max(256, dim_in // 4)
        self.net = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, num_classes)
        )
        # Initialize
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Tri_Fusion_EffB0_Res18_RawCNN"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone A: EfficientNet B0 (Stronger than ResNet18, smaller than B2) ---
        # EfficientNet B0 is ~4M params.
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)

        # --- Backbone B: ResNet18 (Deep, strong hierarchical features, small) ---
        # ResNet18 is ~11M params.
        self.backbone_b = TorchVision("resnet18", in_channels=3).to(device)

        # --- Stream C: Raw CNN (Trained from scratch) ---
        # Extracts low-level features directly from input.
        # This helps with CIFAR-10 specific patterns that ImageNet might miss.
        self.raw_stream = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Dropout2d(p=dropout_prob),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Dropout(dropout_prob)
        )
        
        # Initialize Raw Stream
        for m in self.raw_stream.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Get feature dimensions
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]
            
            f_c = self.raw_stream(dummy)
            dim_c = f_c.shape[1]
            
            fused_dim = dim_a + dim_b + dim_c
            
            # Build Fusion Head
            self.head = FusionHead(fused_dim, num_classes, dropout_prob).to(self.device)
            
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
        
        # Extract features
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = self.raw_stream(x)
        
        # Fuse
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        
        if is_probing:
            return fused
            
        # Classify
        return self.head(fused)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        # Differentiated Learning Rates:
        # 1. Backbones (Pretrained): Low LR (0.1x) to preserve features.
        # 2. Head & Raw Stream (Scratch): Higher LR (1.0x) to learn quickly.
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        backbone_ids = set(id(p) for p in backbone_params)
        
        new_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': lr * 0.1},
            {'params': new_params, 'lr': lr}
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4
        )
        
        # Cosine Annealing Scheduler
        # Estimate steps: CIFAR-10 has 50k images.
        # We don't know batch size exactly here without prm['batch'], 
        # but we can use a generic T_max or rely on the fact that it's 1 epoch.
        # Let's assume a reasonable number of steps or just use a simple decay if we can't get batch size.
        # However, supported_hyperparameters doesn't include 'batch' in the list I defined, 
        # but the framework passes it. I will try to read it, defaulting to 32 if missing.
        batch_size = int(prm.get('batch', 32))
        steps_per_epoch = 50000 // batch_size
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=steps_per_epoch,
            eta_min=lr * 0.001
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
                
                # Step scheduler
                self.scheduler.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()