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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# New Architecture Components: Multi-Stream Attention Fusion
# -------------------------------------------------
class MultiStreamAttentionFusion(nn.Module):
    """
    Fuses features from multiple backbones using a Transformer-style attention mechanism.
    Instead of simple concatenation, it treats the pooled features as a sequence of tokens
    and applies self-attention to allow global interaction between the different backbone
    representations.
    """
    def __init__(self, dims, num_classes, num_heads=4, dropout=0.2):
        super().__init__()
        self.num_streams = len(dims)
        self.num_heads = num_heads
        self.dims = dims
        
        # Project all streams to a common dimension
        common_dim = 512
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, common_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for dim in dims
        ])
        
        # Positional embeddings for the streams (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_streams, common_dim) * 0.02)
        
        # Transformer Encoder Layer
        # Multi-Head Self-Attention
        self.attn = nn.MultiheadAttention(common_dim, num_heads, dropout=dropout, batch_first=True)
        
        # Feed Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(common_dim, common_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim * 2, common_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(common_dim)
        self.norm2 = nn.LayerNorm(common_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(common_dim * self.num_streams, common_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim, num_classes)
        )

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, D_i)
        """
        B = features_list[0].shape[0]
        
        # Project and stack
        projected = []
        for i, feat in enumerate(features_list):
            proj = self.projectors[i](feat)
            projected.append(proj)
        
        # Stack into (B, N, D)
        x = torch.stack(projected, dim=1)
        
        # Add positional embeddings
        x = x + self.pos_embed
        
        # Self-Attention
        # nn.MultiheadAttention expects (L, N, E) if batch_first=False, or (N, L, E) if batch_first=True
        # Here N=B, L=num_streams, E=common_dim
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        # Flatten for classifier
        x = x.flatten(1)
        
        return self.classifier(x)

# -------------------------------------------------
# Net (Multi-Backbone Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # 1. Define Backbones
        # We select 3 diverse backbones to capture different feature representations.
        # EfficientNet-B3: Strong semantic features, moderate size.
        # RegNet-Y-400MF: Different architecture family (SE blocks, different channel widths).
        # MobileNet-V2: Lightweight, inverted residuals, different receptive field characteristics.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # 2. Infer dimensions and build fusion head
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

            dims = [dim_a, dim_b, dim_c]

        # Build Fusion Head
        self.fusion_head = MultiStreamAttentionFusion(dims, num_classes, num_heads=4, dropout=dropout_prob)
        
        # Initialize new parameters
        for m in self.fusion_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.MultiheadAttention):
                # Initialize weights for MHA
                nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    nn.init.zeros_(m.in_proj_bias)
                nn.init.xavier_uniform_(m.out_proj.weight)
                if m.out_proj.bias is not None:
                    nn.init.zeros_(m.out_proj.bias)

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
            return torch.cat([f_a, f_b, f_c], dim=1)
        
        # Fuse using Attention
        features_list = [f_a, f_b, f_c]
        return self.fusion_head(features_list)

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