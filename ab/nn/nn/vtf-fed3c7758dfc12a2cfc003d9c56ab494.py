import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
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
# Fusion Components
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, dim_fused, num_heads=4):
        super().__init__()
        self.proj_a = nn.Linear(dim_a, dim_fused)
        self.proj_b = nn.Linear(dim_b, dim_fused)
        
        self.attn_a = nn.MultiheadAttention(dim_fused, num_heads, batch_first=True)
        self.attn_b = nn.MultiheadAttention(dim_fused, num_heads, batch_first=True)
        
        self.norm1_a = nn.LayerNorm(dim_fused)
        self.norm2_a = nn.LayerNorm(dim_fused)
        self.norm1_b = nn.LayerNorm(dim_fused)
        self.norm2_b = nn.LayerNorm(dim_fused)
        
        self.ffn_a = nn.Sequential(
            nn.Linear(dim_fused, dim_fused * 2),
            nn.GELU(),
            nn.Linear(dim_fused * 2, dim_fused)
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(dim_fused, dim_fused * 2),
            nn.GELU(),
            nn.Linear(dim_fused * 2, dim_fused)
        )
        
        self.out_proj = nn.Linear(dim_fused * 2, dim_fused)
        
        # Initialize weights properly for stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_a, x_b):
        h_a = self.proj_a(x_a).unsqueeze(1) # [B, 1, D]
        h_b = self.proj_b(x_b).unsqueeze(1) # [B, 1, D]
        
        # A refines using B
        out_a_raw, _ = self.attn_a(h_a, h_b, h_b)
        out_a = self.norm1_a(h_a + out_a_raw)
        out_a = self.norm2_a(out_a + self.ffn_a(out_a))
        
        # B refines using A
        out_b_raw, _ = self.attn_b(h_b, h_a, h_a)
        out_b = self.norm1_b(h_b + out_b_raw)
        out_b = self.norm2_b(out_b + self.ffn_b(out_b))
        
        fused = torch.cat([out_a.squeeze(1), out_b.squeeze(1)], dim=1)
        return self.out_proj(fused)

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Cross_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet B3: features output 512 channels (if truncate=1 removes head? No, head is avgpool+dropout+fc)
        # Standard EfficientNet B3: 
        # features -> [B, 512, 7, 7] (for 224 input)
        # If we truncate=1, we keep features.
        # Let's verify output dims.
        # EfficientNet B3 features: 512 channels.
        # EfficientNet B1 features: 320 channels.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        # We will probe dimensions to be safe.
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Compute dimensions directly from backbones to avoid recursion issues
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            dim_a = adaptive_pool_flatten(feat_a).shape[1]
            dim_b = adaptive_pool_flatten(feat_b).shape[1]
            
            # Fusion Dimension: Let's use 256
            dim_fused = 256
            
            # Initialize Fusion
            self.fusion = CrossAttentionFusion(dim_a, dim_b, dim_fused, num_heads=4)
            self.classifier = nn.Linear(dim_fused, num_classes)
            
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
        
        # Get features
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Pool to global vectors
        v_a = adaptive_pool_flatten(feat_a)
        v_b = adaptive_pool_flatten(feat_b)
        
        # Fuse
        fused = self.fusion(v_a, v_b)
        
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