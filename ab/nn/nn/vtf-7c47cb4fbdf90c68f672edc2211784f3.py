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
# New Architecture Components: Vision Transformer Fusion
# -------------------------------------------------

class TransformerBlock(nn.Module):
    """
    Standard Transformer Encoder Block with Pre-Norm.
    Used to fuse features from multiple backbones.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D)
        # Self-Attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.dropout(attn_out)
        
        # FFN
        x = x + self.mlp(self.norm2(x))
        return x

class ViTStyleFusionHead(nn.Module):
    """
    Takes a list of feature vectors (one per backbone), projects them to a common dimension,
    treats them as a sequence of tokens, and processes them with Transformer blocks.
    This allows the model to learn complex interactions between the different backbone representations.
    """
    def __init__(self, input_dims, num_classes, dropout=0.2, dim=256, depth=2, num_heads=4):
        super().__init__()
        self.num_backbones = len(input_dims)
        
        # Project each backbone's feature vector to the common dimension
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_in, dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for dim_in in input_dims
        ])
        
        # Learnable class token (or just use mean pooling of the sequence)
        # Let's add a learnable [CLS] token to aggregate information
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        
        # Transformer Encoder
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio=4.0, dropout=dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, D_i)
        Returns: (B, num_classes)
        """
        B = features_list[0].shape[0]
        
        # Project and stack
        projected = [self.projectors[i](features_list[i]) for i in range(self.num_backbones)]
        # projected: List of (B, dim)
        
        # Stack to (B, N, dim)
        x = torch.stack(projected, dim=1)
        
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1) # (B, N+1, dim)
        
        # Transformer Blocks
        for block in self.blocks:
            x = block(x)
            
        # Take CLS token output
        cls_out = x[:, 0]
        cls_out = self.norm(cls_out)
        
        return self.classifier(cls_out)

# -------------------------------------------------
# Net (ViT-Style Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]
        
        # --- Backbones ---
        # 1. EfficientNet B3 (Strong semantic, heavy)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # 2. RegNet Y 400MF (Different family, efficient)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # 3. MobileNetV2 (Lightweight, different receptive fields)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # 4. ConvNeXt Tiny (Modern CNN, large kernel, strong)
        # ConvNeXt Tiny is ~29M params, which is too big on its own if we add others.
        # Let's stick to 3 backbones to stay under 30M total.
        # EfficientNet B3: ~12M
        # RegNet Y 400MF: ~4M
        # MobileNetV2: ~2.2M
        # Total backbones: ~18M
        # Head: ~1M
        # Total: ~19M. Safe.
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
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
            
            # Build ViT-Style Fusion Head
            # Common dimension for the transformer: 256
            # Depth: 2 blocks
            # Heads: 4
            self.head = ViTStyleFusionHead(
                input_dims=[dim_a, dim_b, dim_c],
                num_classes=num_classes,
                dropout=dropout_prob,
                dim=256,
                depth=2,
                num_heads=4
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
        
        # Extract features
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        if is_probing:
            # Return concatenated features for dimension probing if needed externally
            # But since we build head in init, this is just a safety return
            return torch.cat([f_a, f_b, f_c], dim=1)
        
        # Fuse via ViT-Style Head
        return self.head([f_a, f_b, f_c])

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