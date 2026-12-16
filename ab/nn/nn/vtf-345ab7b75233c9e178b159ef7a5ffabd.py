import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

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
    return x.flatten(1) if x.ndim > 1 else x

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))
        
        # Backbone A: EfficientNet B0 (Strong global features, lightweight)
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # Backbone B: MobileNet V2 (Modern architecture, different inductive bias, lightweight)
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # Fusion Head: Multi-layer MLP with attention-like gating
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe each backbone individually to get its output dimension
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            
            # Project to a common dimension for the head
            self.proj_a = nn.Linear(dim_a, 256)
            self.proj_b = nn.Linear(dim_b, 256)
            
            # Gating mechanism
            self.gate = nn.Sequential(
                nn.Linear(256 * 2, 256 * 2),
                nn.GELU(),
                nn.Linear(256 * 2, 256 * 2),
                nn.Sigmoid()
            )
            
            self.head = nn.Sequential(
                nn.Linear(256 * 2, 512),
                nn.GELU(),
                nn.Dropout(p=dropout_prob),
                nn.Linear(512, num_classes)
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
        
        # Branch A
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # Branch B
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        if is_probing:
            return torch.cat([f_a, f_b], dim=1)
            
        # Project each branch
        pa = self.proj_a(f_a)
        pb = self.proj_b(f_b)
        
        # Concatenate projected features
        fused_proj = torch.cat([pa, pb], dim=1)
        
        # Apply gating
        gate_weights = self.gate(fused_proj)
        gated = fused_proj * gate_weights
        
        # Final classification
        return self.head(gated)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        # Differential Learning Rates
        # Backbones: Lower LR to preserve pretrained features
        # Projections and Gating: Medium LR
        # Head: Higher LR to adapt quickly
        
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters())
        params_proj = list(self.proj_a.parameters()) + list(self.proj_b.parameters())
        params_gate = list(self.gate.parameters())
        params_head = list(self.head.parameters())

        param_groups = [
            {"params": params_a, "lr": lr * 0.1},
            {"params": params_b, "lr": lr * 0.1},
            {"params": params_proj, "lr": lr},
            {"params": params_gate, "lr": lr},
            {"params": params_head, "lr": lr * 5}
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4
        )
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)

                with autocast("cuda", enabled=self.use_amp):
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
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()