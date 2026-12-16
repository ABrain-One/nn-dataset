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
# New Architecture Components: Hierarchical Multi-Scale Fusion
# -------------------------------------------------

class MultiScaleEncoder(nn.Module):
    """
    Takes a single 4D feature map and generates a sequence of tokens representing
    different spatial granularities (e.g., 7x7, 3x3, 1x1).
    This allows the Transformer to attend to fine details and global semantics
    within the same sequence.
    """
    def __init__(self, in_channels, out_dim, dropout_prob):
        super().__init__()
        self.in_channels = in_channels
        self.out_dim = out_dim
        
        # Project input channels to out_dim
        self.proj = nn.Conv2d(in_channels, out_dim, kernel_size=1, bias=False)
        
        # We will extract features at 3 scales: 7x7, 3x3, 1x1
        # We use AdaptiveAvgPool to ensure consistent spatial sizes for the Transformer
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(7),
            nn.AdaptiveAvgPool2d(3),
            nn.AdaptiveAvgPool2d(1)
        ])
        
        # Learnable positional embeddings for each scale
        # 7x7 = 49 tokens, 3x3 = 9 tokens, 1x1 = 1 token. Total = 59 tokens.
        self.pos_embed = nn.Parameter(torch.zeros(1, 59, out_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)
        
        tokens = []
        for pool in self.pools:
            pooled = pool(x) # (B, out_dim, h, w)
            B, C, h, w = pooled.shape
            flat = pooled.flatten(2).transpose(1, 2) # (B, h*w, out_dim)
            tokens.append(flat)
        
        # Concatenate all tokens: (B, 59, out_dim)
        seq = torch.cat(tokens, dim=1)
        seq = seq + self.pos_embed
        seq = self.dropout(seq)
        
        return seq

class TransformerEncoder(nn.Module):
    """
    Standard Transformer Encoder Block.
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
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.dropout(attn_out)
        
        x = x + self.mlp(self.norm2(x))
        return x

class HierarchicalFusionHead(nn.Module):
    """
    Fuses features from multiple backbones using a shared Transformer Encoder.
    Each backbone's features are converted to a multi-scale token sequence.
    These sequences are concatenated and processed by the Transformer.
    A learnable [CLS] token aggregates the information.
    """
    def __init__(self, input_dims, num_classes, dropout_prob, dim=256, depth=2, num_heads=4):
        super().__init__()
        self.num_backbones = len(input_dims)
        
        # Multi-scale encoders for each backbone
        self.encoders = nn.ModuleList([
            MultiScaleEncoder(dim_in, dim, dropout_prob) for dim_in in input_dims
        ])
        
        # Total tokens: 3 backbones * 59 tokens + 1 CLS token = 178 tokens
        # We add a learnable CLS token to the sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Transformer Encoder
        self.blocks = nn.ModuleList([
            TransformerEncoder(dim, num_heads, mlp_ratio=4.0, dropout=dropout_prob)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, C_i, H_i, W_i)
        Returns: (B, num_classes)
        """
        B = features_list[0].shape[0]
        
        # Encode each backbone's features into multi-scale tokens
        token_seqs = [self.encoders[i](features_list[i]) for i in range(self.num_backbones)]
        
        # Concatenate all token sequences: (B, N_total, dim)
        # N_total = 3 * 59 = 177
        x = torch.cat(token_seqs, dim=1)
        
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1) # (B, 178, dim)
        
        # Transformer Blocks
        for block in self.blocks:
            x = block(x)
            
        # Take CLS token output
        cls_out = x[:, 0]
        cls_out = self.norm(cls_out)
        
        return self.classifier(cls_out)

# -------------------------------------------------
# Net (Hierarchical Multi-Scale Fusion Architecture)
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
        
        # We need to know the feature dimensions to build the fusion.
        # We will infer them dynamically.
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions
            f_a = self.backbone_a(dummy)
            f_b = self.backbone_b(dummy)
            f_c = self.backbone_c(dummy)
            
            # Ensure they are 4D for the encoder
            if f_a.dim() == 2: f_a = f_a.unsqueeze(-1).unsqueeze(-1)
            if f_b.dim() == 2: f_b = f_b.unsqueeze(-1).unsqueeze(-1)
            if f_c.dim() == 2: f_c = f_c.unsqueeze(-1).unsqueeze(-1)
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            # Build Hierarchical Fusion Head
            # Common dimension for the transformer: 256
            # Depth: 2 blocks
            # Heads: 4
            self.head = HierarchicalFusionHead(
                input_dims=[dim_a, dim_b, dim_c],
                num_classes=num_classes,
                dropout_prob=dropout_prob,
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
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)
        f_c = self.backbone_c(x)
        
        # Ensure 4D
        if f_a.dim() == 2: f_a = f_a.unsqueeze(-1).unsqueeze(-1)
        if f_b.dim() == 2: f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        if f_c.dim() == 2: f_c = f_c.unsqueeze(-1).unsqueeze(-1)
        
        if is_probing:
            # Return concatenated flattened features for dimension probing if needed externally
            return torch.cat([adaptive_pool_flatten(f_a), adaptive_pool_flatten(f_b), adaptive_pool_flatten(f_c)], dim=1)
        
        # Fuse via Hierarchical Head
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