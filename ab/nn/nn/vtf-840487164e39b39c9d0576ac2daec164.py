import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

# -------------------------------------------------
# Wrapper & Helpers (FIXED)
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
# AMP / Hyperparams (FIXED)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Multi-Scale Gated Fusion
# -------------------------------------------------
class MultiScaleGatedFusion(nn.Module):
    """
    Fuses two spatial feature maps using:
    1. 1x1 projections to common dim
    2. Multi-scale pooling (global avg, max, and spatial std)
    3. Gated combination with residual MLP
    4. Initialized for pass-through behavior
    """
    def __init__(self, dim_a, dim_b, dim_out=512):
        super().__init__()
        self.dim_out = dim_out
        
        # Project to common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Gated fusion: takes [avg_a, avg_b] -> gate of size dim_out
        self.gate_fc = nn.Linear(dim_out * 2, dim_out)
        nn.init.zeros_(self.gate_fc.weight)
        nn.init.zeros_(self.gate_fc.bias)
        
        # MLP refinement on pooled features (dim_out*2 -> dim_out)
        self.mlp = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, dim_out),
        )
        # Initialize MLP to near-identity (first layer zero, last identity)
        nn.init.zeros_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.eye_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        
        self.ln = nn.LayerNorm(dim_out)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feat_a, feat_b):
        # feat_a: (B, C_a, H, W), feat_b: (B, C_b, H, W)
        
        # Project to common dim
        a = self.proj_a(feat_a)  # (B, D, H, W)
        b = self.proj_b(feat_b)  # (B, D, H, W)
        
        # Multi-scale pooling: global avg + max + std
        a_avg = a.mean(dim=(2, 3))          # (B, D)
        a_max = F.adaptive_max_pool2d(a, (1, 1)).flatten(1)  # (B, D)
        b_avg = b.mean(dim=(2, 3))          # (B, D)
        b_max = F.adaptive_max_pool2d(b, (1, 1)).flatten(1)  # (B, D)
        
        a_std = a.std(dim=(2, 3), unbiased=False)  # (B, D)
        b_std = b.std(dim=(2, 3), unbiased=False)  # (B, D)
        
        # Combine: use avg for gate, full multi-scale for fusion
        a_feat = torch.cat([a_avg, a_max, a_std], dim=1)  # (B, 3D)
        b_feat = torch.cat([b_avg, b_max, b_std], dim=1)  # (B, 3D)
        
        # Gate from avg features
        gate_input = torch.cat([a_avg, b_avg], dim=1)  # (B, 2D)
        gate = torch.sigmoid(self.gate_fc(gate_input))  # (B, D)
        
        # Gated combination of avg features
        fused = gate * a_avg + (1 - gate) * b_avg  # (B, D)
        
        # MLP refinement on [fused, max-combined]
        max_fused = gate * a_max + (1 - gate) * b_max
        mlp_in = torch.cat([fused, max_fused], dim=1)  # (B, 2D)
        fused = self.mlp(mlp_in)
        fused = self.ln(fused)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleGated"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones with truncate=2 to get spatial features
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Align spatial dimensions
            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
        self.fusion = MultiScaleGatedFusion(dim_a, dim_b, dim_out=512).to(self.device)
        self.classifier = nn.Linear(512, num_classes).to(self.device)
        
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)
        
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Align spatial dimensions
        if feat_a.shape[2:] != feat_b.shape[2:]:
            if feat_a.shape[2] < feat_b.shape[2]:
                feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
            else:
                feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
        
        fused = self.fusion(feat_a, feat_b)
        
        if is_probing: return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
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
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()