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
    return x.flatten(1) if x.ndim > 4 else x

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
# New Architectural Components
# -------------------------------------------------

class TransformerFusionHead(nn.Module):
    """
    A lightweight Transformer encoder that fuses features from multiple backbones.
    Input: List of feature vectors (B, D_i).
    Process:
    1. Project all to a common dimension (D).
    2. Add learnable positional embeddings (one per backbone).
    3. Apply Transformer Encoder layers (Self-Attention + FFN).
    4. Pool the output sequence (mean or take first token) and classify.
    """
    def __init__(self, dims, num_classes, dropout=0.2, common_dim=256, num_layers=2, num_heads=8):
        super().__init__()
        self.num_backbones = len(dims)
        self.common_dim = common_dim
        
        # Projectors to common dimension
        self.projectors = nn.ModuleList([
            nn.Linear(dim, common_dim) for dim in dims
        ])
        
        # Positional Embeddings for each backbone
        # FIX: Use self.num_backbones instead of undefined variable
        self.pos_embed = nn.Parameter(torch.randn(self.num_backbones, common_dim) * 0.02)
        
        # Transformer Encoder Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=common_dim, 
            nhead=num_heads, 
            dim_feedforward=common_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.LayerNorm(common_dim),
            nn.Dropout(dropout),
            nn.Linear(common_dim, num_classes)
        )

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, D_i)
        Returns: (B, num_classes)
        """
        B = features_list[0].shape[0]
        
        # Project to common dimension
        projected = []
        for i, feat in enumerate(features_list):
            p = self.projectors[i](feat) # (B, D)
            projected.append(p)
        
        # Stack to (B, N, D)
        x = torch.stack(projected, dim=1)
        
        # Add positional embeddings
        x = x + self.pos_embed.unsqueeze(0)
        
        # Transformer Encoder
        x = self.transformer(x) # (B, N, D)
        
        # Pool: Mean over the sequence of backbone features
        pooled = x.mean(dim=1) # (B, D)
        
        return self.classifier(pooled)


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # 1. Backbone A: EfficientNet B3 (Strong semantic, high capacity)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # 2. Backbone B: RegNet Y 400MF (Different family, efficient)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # 3. Backbone C: MobileNetV2 (Lightweight, different receptive field)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # 4. Fusion Head: Transformer over the pooled features
        # We need to infer the output dimensions of the backbones first.
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]
            
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            dim_c = f_c.shape[1]
            
            dims = [dim_a, dim_b, dim_c]
            
        # Build Transformer Fusion Head
        # common_dim = 256 is a good balance.
        # num_layers = 2 is sufficient for fusion.
        # num_heads = 8.
        self.fusion_head = TransformerFusionHead(
            dims=dims,
            num_classes=num_classes,
            dropout=dropout_prob,
            common_dim=256,
            num_layers=2,
            num_heads=8
        )
        
        # Initialize new parameters
        for m in self.fusion_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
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
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        if is_probing:
            # Return a dummy vector of the correct size for probing if needed.
            # Since the head is built in init, we don't strictly need probing for construction,
            # but if external code calls forward with is_probing=True expecting a vector,
            # we should return a vector.
            # The classifier output is (B, num_classes).
            # Let's just return the fused features before classification?
            # The head returns logits.
            # If is_probing is True, we might want to return the intermediate features.
            # But the existing code returns `fused` (concatenated features) for probing.
            # To be safe, let's return the concatenated features if probing,
            # otherwise the logits.
            return torch.cat([f_a, f_b, f_c], dim=1)
        
        # Fuse via Transformer
        logits = self.fusion_head([f_a, f_b, f_c])
        
        return logits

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