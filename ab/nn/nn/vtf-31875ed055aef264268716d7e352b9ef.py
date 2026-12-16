import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
import torch.nn.functional as F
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
# Custom Modules
# -------------------------------------------------
class AttentionGate(nn.Module):
    """
    Lightweight attention gate to re-weight feature vectors.
    Input: (B, D)
    Output: (B, D)
    """
    def __init__(self, dim, dropout_prob=0.0):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, D)
        return x * self.fc(x)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "EffNetB0_ResNet18_AttentionFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet B0: Strong, compact features (1280-dim)
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # ResNet18: Strong, classic features (512-dim)
        # Using truncate=1 removes the final Linear layer, leaving the feature extractor
        self.backbone_b = TorchVision("resnet18", in_channels=3).to(device)

        # --- Fusion Head ---
        # Infer dimensions dynamically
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
            
            fused_dim = dim_a + dim_b
            
            # Build Fusion Head
            # 1. Attention Gate on concatenated features
            self.attention_gate = AttentionGate(fused_dim, dropout_prob).to(self.device)
            
            # 2. MLP Classifier
            # fused_dim -> 1024 -> num_classes
            self.classifier = nn.Sequential(
                nn.Linear(fused_dim, 1024),
                nn.BatchNorm1d(1024),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(1024, num_classes)
            ).to(self.device)
            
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
        
        # Fuse
        fused = torch.cat([f_a, f_b], dim=1)
        
        if is_probing:
            return fused
            
        # Apply Attention
        gated = self.attention_gate(fused)
        
        # Classify
        return self.classifier(gated)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differentiated Learning Rates:
        # 1. Backbones: Low LR (0.1x base) to preserve pretrained features
        # 2. Head (Attention + Classifier): High LR (1.0x base) to learn quickly
        base_lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.attention_gate.parameters()) + list(self.classifier.parameters())
        
        # Ensure no overlap
        backbone_ids = set(id(p) for p in backbone_params)
        head_params = [p for p in head_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.1},
            {'params': head_params, 'lr': base_lr}
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4
        )
        
        # Cosine Annealing Scheduler for the single epoch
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
                
                # Step scheduler
                self.scheduler.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()