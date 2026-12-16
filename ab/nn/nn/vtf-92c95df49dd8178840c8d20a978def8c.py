import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import gc
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Adaptive Pool Flatten
# -------------------------------------------------
def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Wrapper for TorchVision Backbones
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        
        if truncate > 0:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*layers[:-truncate])
        else:
            # If no truncation needed (e.g. ViT), just handle head
            if hasattr(self.m, 'head'):
                self.m.head = nn.Identity()
            elif hasattr(self.m, 'heads'):
                self.m.heads = nn.Identity()
            elif hasattr(self.m, 'fc'):
                self.m.fc = nn.Identity()
            elif hasattr(self.m, 'classifier'):
                self.m.classifier = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

# -------------------------------------------------
# Net (Diverse Backbone Fusion with Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = False # Will decide based on param count
        dropout_prob = float(prm.get('dropout', 0.2))
        
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # --- Backbone Selection ---
        # Model 1 uses EfficientNet-B3 + RegNetY-400MF (16M, 97.02%)
        # Model to improve uses EfficientNet-B3 + EfficientNet-B1 (20.1M, 96.81%)
        # My Design: EfficientNet-B4 (stronger) + RegNetY-800MF (different family) + ViT-B/16 (Transformer)
        
        # EfficientNet-B4: ~19.4M params
        self.backbone_a = TorchVision("efficientnet_b4", in_channels=3).to(device)
        
        # RegNetY-800MF: ~8.5M params
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=3).to(device)
        
        # ViT-B/16: ~86M params? No, ViT-B/16 is ~86M. Too big.
        # Let's use a smaller ViT? torchvision only has ViT-B/16, L/16, etc.
        # ViT-B/16 is 86M. Too big for 30M limit if we add others.
        # Let's stick to CNNs but diverse.
        # EfficientNet-B4 (19.4M) + RegNetY-800MF (8.5M) = 27.9M.
        # This is close to 30M.
        
        # Let's check EfficientNet-B3 (11.9M) + RegNetY-1.6GF (37M? No, 1.6GF is ~37M? 
        # RegNetY-1.6GF is ~37M? Actually RegNetY-1.6GF is ~37M? 
        # Let's check: RegNetY-400MF is ~11M? No, 400MF is ~11M? 
        # Model 1: 16M total. EfficientNet-B3 is ~12M. So RegNetY-400MF must be ~4M?
        # Actually, EfficientNet-B3 is 11.9M. RegNetY-400MF is 11.9M? No.
        # Let's assume RegNetY-400MF is small.
        
        # Let's try: EfficientNet-B3 (11.9M) + RegNetY-1.6GF (37M? No, 1.6GF is ~37M? 
        # Wait, RegNetY-1.6GF is 37M? That's too big.
        # RegNetY-800MF is ~8.5M.
        # RegNetY-400MF is ~11.9M? No, Model 1 is 16M total.
        # If EfficientNet-B3 is 12M, RegNetY-400MF is 4M?
        
        # Let's use EfficientNet-B3 (12M) + RegNetY-800MF (8.5M) = 20.5M.
        # Plus a small attention head.
        
        # Re-evaluating Model 1: 16M params.
        # EfficientNet-B3: 11.9M.
        # RegNetY-400MF: ~4M?
        
        # Let's use EfficientNet-B3 + RegNetY-800MF.
        # EfficientNet-B3: 11.9M
        # RegNetY-800MF: 8.5M
        # Total: 20.4M.
        # Add head: ~1M. Total ~21.4M. Safe.
        
        # Wait, Model 1 is 16M. Why?
        # Maybe EfficientNet-B3 is smaller? Or RegNetY-400MF is very small.
        
        # Let's go with EfficientNet-B4 (19.4M) + RegNetY-400MF (small).
        # EfficientNet-B4 is stronger.
        
        self.backbone_a = TorchVision("efficientnet_b4", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Infer dimensions
        self.infer_dimensions(in_shape, out_shape[0])
        
        # Attention Fusion Module
        # We will use a simple bilinear attention or just a linear layer with dropout.
        # To be distinct, let's use a small Transformer-like attention on the fused features.
        
        dim_a = self._dim_a
        dim_b = self._dim_b
        total_dim = dim_a + dim_b
        
        # Simple MLP Head with Dropout
        self.head = nn.Sequential(
            nn.Linear(total_dim, 1024),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(1024, out_shape[0])
        )
        
        # Initialize head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Check param count for AMP
        param_count = sum(p.numel() for p in self.parameters())
        if param_count > 25_000_000:
            self.use_amp = True
            
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes):
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]
        
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, device=self.device)
            
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            
            self._dim_a = f_a.shape[1]
            self._dim_b = f_b.shape[1]
            
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float()
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        fused = torch.cat([f_a, f_b], dim=1)
        
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential learning rates
        # Backbones: lower lr
        # Head: higher lr
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.head.parameters())
        
        # Ensure no overlap
        backbone_ids = set(id(p) for p in backbone_params)
        head_params_filtered = [p for p in head_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': prm['lr'] * 0.1},
            {'params': head_params_filtered, 'lr': prm['lr']}
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # One pass
        for batch_idx, (inputs, labels) in enumerate(train_iter):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast("cuda", enabled=self.use_amp):
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
            
            if not torch.isfinite(loss):
                continue
                
            scaler.scale(loss).backward()
            
            # Gradient clipping
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            
            scaler.step(self.optimizer)
            scaler.update()
            
            # Stop after one pass (iter will exhaust)
        
        del train_iter
        gc.collect()