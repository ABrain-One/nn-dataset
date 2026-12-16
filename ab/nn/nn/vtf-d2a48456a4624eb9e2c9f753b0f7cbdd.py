import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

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
# New Fusion Architecture: Cross-Attention Fusion
# -------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Fuses features from two backbones (EfficientNet-B3 and B1) using Cross-Attention.
    This allows the network to learn which spatial regions from the lighter backbone (B1)
    are relevant to the heavier backbone (B3) features, leveraging the complementary
    resolution and capacity of the two models.
    """
    def __init__(self, dim_b3, dim_b1, num_heads=8, dropout=0.1):
        super().__init__()
        # Project both backbones to a common dimension for attention
        self.proj_b3 = nn.Linear(dim_b3, 256)
        self.proj_b1 = nn.Linear(dim_b1, 256)
        
        # Cross Attention: Query from B3, Key/Value from B1
        # This lets B3 "query" B1's spatial features
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        # Self Attention on the fused result
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        
        self.ffn = nn.Sequential(
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.Dropout(dropout)
        )
        
        self.norm3 = nn.LayerNorm(256)
        
        # Final projection to classifier input
        self.out_proj = nn.Linear(256, 256)

    def forward(self, feat_b3, feat_b1):
        # feat_b3: (B, N1, C1) -> (B, N1, 256)
        # feat_b1: (B, N2, C2) -> (B, N2, 256)
        q = self.proj_b3(feat_b3)
        k = self.proj_b1(feat_b1)
        v = self.proj_b1(feat_b1)
        
        # Cross Attention: Q from B3, K/V from B1
        # Output shape: (B, N1, 256)
        attn_out, _ = self.cross_attn(q, k, v)
        
        # Residual Connection
        x = q + attn_out
        x = self.norm1(x)
        
        # Self Attention on the fused features
        sa_out, _ = self.self_attn(x, x, x)
        x = x + sa_out
        x = self.norm2(x)
        
        # FFN
        ffn_out = self.ffn(x)
        x = x + ffn_out
        x = self.norm3(x)
        
        # Global Average Pooling over the sequence dimension (spatial locations)
        # This aggregates the spatially-aware fused features into a single vector
        pooled = x.mean(dim=1)
        
        return self.out_proj(pooled)

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3: Take spatial features (truncate=2 keeps the last conv block output)
        # EfficientNet-B1: Take spatial features (truncate=2 keeps the last conv block output)
        
        # Note: EfficientNet architectures in torchvision:
        # features is a Sequential of blocks. The last block outputs a feature map.
        # If we truncate=2, we remove the classifier. The output is (B, C, H, W).
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        # We need to know the dimensions to build the fusion module.
        # We will do this in infer_dimensions_dynamically.
        
        self.fusion_module = None
        self.classifier = None
        self._scaler = GradScaler("cuda", enabled=self.use_amp)
        
        # Initialize with dummy dimensions to avoid errors, will be updated in infer
        self.infer_dimensions_dynamically(in_shape, out_shape[0])

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Get feature maps from backbones
            feat_a = self.backbone_a(dummy) # (1, C_a, H_a, W_a)
            feat_b = self.backbone_b(dummy) # (1, C_b, H_b, W_b)
            
            # Resize feat_b to match feat_a spatial dimensions for cross-attention
            # This is crucial for cross-attention where Q and K/V should have same sequence length
            # Or we can keep them different, but MultiheadAttention requires K and V to have same seq len as each other, 
            # and Q can be different. 
            # However, for simplicity and better alignment, let's resize B1 to B3's spatial size.
            # B3 output size is typically smaller than B1 if they have same input? 
            # Actually, EfficientNet-B3 has larger stride in some layers? 
            # Let's just resize B1 to B3's spatial dimensions to make sequence lengths match.
            
            H_a, W_a = feat_a.shape[2], feat_a.shape[3]
            H_b, W_b = feat_b.shape[2], feat_b.shape[3]
            
            if (H_a, W_a) != (H_b, W_b):
                feat_b = torch.nn.functional.interpolate(feat_b, size=(H_a, W_a), mode='bilinear', align_corners=False)
            
            # Flatten spatial dimensions for attention
            # (B, C, H, W) -> (B, H*W, C)
            B, C_a, H, W = feat_a.shape
            feat_a_flat = feat_a.flatten(2).transpose(1, 2) # (B, H*W, C_a)
            
            B, C_b, H, W = feat_b.shape
            feat_b_flat = feat_b.flatten(2).transpose(1, 2) # (B, H*W, C_b)
            
            dim_a = C_a
            dim_b = C_b
            
            # Build Fusion Module
            self.fusion_module = CrossAttentionFusion(dim_a, dim_b, num_heads=8, dropout=0.1).to(self.device)
            
            # Test forward pass to get final dimension
            fused_feat = self.fusion_module(feat_a_flat, feat_b_flat)
            dim_fused = fused_feat.shape[1]
            
        self.classifier = nn.Linear(dim_fused, num_classes).to(self.device)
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
        
        # Get feature maps from both backbones
        feat_a = self.backbone_a(x) # (B, C_a, H_a, W_a)
        feat_b = self.backbone_b(x) # (B, C_b, H_b, W_b)
        
        # Resize B1 features to match B3 spatial dimensions
        H_a, W_a = feat_a.shape[2], feat_a.shape[3]
        H_b, W_b = feat_b.shape[2], feat_b.shape[3]
        
        if (H_a, W_a) != (H_b, W_b):
            feat_b = torch.nn.functional.interpolate(feat_b, size=(H_a, W_a), mode='bilinear', align_corners=False)
        
        # Flatten for attention
        B, C_a, H, W = feat_a.shape
        feat_a_flat = feat_a.flatten(2).transpose(1, 2) # (B, H*W, C_a)
        
        B, C_b, H, W = feat_b.shape
        feat_b_flat = feat_b.flatten(2).transpose(1, 2) # (B, H*W, C_b)
        
        # Fuse using Cross-Attention
        fused = self.fusion_module(feat_a_flat, feat_b_flat)
        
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