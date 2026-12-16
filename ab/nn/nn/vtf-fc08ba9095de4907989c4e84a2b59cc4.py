import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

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
# Advanced Fusion Module: Multi-scale Spatial Attention Fusion
# -------------------------------------------------
class SpatialAttentionFusion(nn.Module):
    """
    Fuses spatial feature maps from two backbones using a lightweight self-attention
    mechanism over a small spatial grid (e.g., 4x4). This allows the model to learn
    spatial correspondences and interactions between the features of the two backbones
    before global pooling.
    """
    def __init__(self, dim_a, dim_b, spatial_size=4, dim_out=512):
        super().__init__()
        self.spatial_size = spatial_size
        self.dim_out = dim_out
        
        # Project inputs to a common dimension and spatial size
        # Inputs are expected to be (B, C, H, W)
        # We will resize them to (spatial_size, spatial_size) if needed, or assume they are close.
        # Actually, it's safer to project channels first, then resize spatially to a fixed small grid.
        
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1)
        
        # Positional Encoding for the spatial grid (4x4 = 16 tokens)
        self.pos_embed = nn.Parameter(torch.zeros(1, spatial_size * spatial_size, dim_out))
        
        # Simple Self-Attention Block
        # We use a single head or few heads to keep params low and training fast.
        # Let's use 4 heads.
        self.attn = nn.MultiheadAttention(embed_dim=dim_out, num_heads=4, batch_first=True)
        self.ln1 = nn.LayerNorm(dim_out)
        
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Linear(dim_out * 2, dim_out)
        )
        self.ln2 = nn.LayerNorm(dim_out)
        
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feat_a, feat_b):
        # feat_a, feat_b: (B, C, H, W)
        # Resize to spatial_size x spatial_size
        feat_a = F.adaptive_avg_pool2d(feat_a, (self.spatial_size, self.spatial_size))
        feat_b = F.adaptive_avg_pool2d(feat_b, (self.spatial_size, self.spatial_size))
        
        # Project to dim_out
        a = self.proj_a(feat_a) # (B, D, S, S)
        b = self.proj_b(feat_b) # (B, D, S, S)
        
        # Concatenate along channel dimension to form a set of 2*S*S tokens?
        # Or treat them as two sequences and do cross-attention?
        # Simpler: Concatenate into a single sequence of length 2*S*S.
        # This allows self-attention to mix info between A and B spatially.
        
        B, C, S, _ = a.shape
        L = S * S
        
        a_flat = a.flatten(2).transpose(1, 2) # (B, L, D)
        b_flat = b.flatten(2).transpose(1, 2) # (B, L, D)
        
        # Add positional embeddings
        # We need distinct positions for A and B? Or just stack them?
        # Let's stack them: [A_tokens, B_tokens]
        x = torch.cat([a_flat, b_flat], dim=1) # (B, 2L, D)
        
        # Create positional embeddings for 2L tokens
        # We can reuse the same pos_embed for both halves, or extend it.
        # Simplest: just add the same pos_embed to both halves. This implies spatial alignment.
        pos = self.pos_embed.expand(B, -1, -1)
        x = x + torch.cat([pos, pos], dim=1)
        
        # Self Attention
        x_norm = self.ln1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.ln2(x + ffn_out)
        
        # Global Average Pooling over the 2L tokens
        # This effectively pools over both the A and B spatial maps
        fused = x.mean(dim=1) # (B, D)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialAttentionFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial features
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
            
            # Determine channel dimensions
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Target dimension for fusion
            dim_out = 512
            
        self.fusion = SpatialAttentionFusion(dim_a, dim_b, spatial_size=4, dim_out=dim_out).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
        # Initialize classifier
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