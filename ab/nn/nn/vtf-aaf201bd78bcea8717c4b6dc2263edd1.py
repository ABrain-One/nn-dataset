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
# New Architectural Components
# -------------------------------------------------

class SpatialCrossAttention(nn.Module):
    """
    Cross-attention where the Query comes from one feature map and Key/Value from another.
    This allows one backbone's spatial features to be refined by the other's spatial context.
    """
    def __init__(self, dim_q, dim_kv, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_q // num_heads
        
        # Projections
        self.q_proj = nn.Linear(dim_q, dim_q)
        self.k_proj = nn.Linear(dim_kv, dim_q)
        self.v_proj = nn.Linear(dim_kv, dim_q)
        
        self.out_proj = nn.Linear(dim_q, dim_q)
        self.norm = nn.LayerNorm(dim_q)
        self.dropout = nn.Dropout(dropout)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_q, dim_q * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_q * 2, dim_q),
            nn.Dropout(dropout)
        )
        self.norm_ffn = nn.LayerNorm(dim_q)

    def forward(self, x_q, x_kv):
        """
        x_q: (B, C_q, H_q, W_q)
        x_kv: (B, C_kv, H_kv, W_kv)
        Returns: (B, C_q, H_q, W_q)
        """
        B, C_q, H_q, W_q = x_q.shape
        H_kv, W_kv = x_kv.shape[2], x_kv.shape[3]
        
        # Flatten spatial dims to (B, N, C)
        q = x_q.flatten(2).permute(0, 2, 1) # (B, N_q, C_q)
        kv = x_kv.flatten(2).permute(0, 2, 1) # (B, N_kv, C_kv)
        
        # Project
        q = self.q_proj(q)
        k = self.k_proj(kv)
        v = self.v_proj(kv)
        
        # Reshape for multi-head
        q = q.view(B, H_q * W_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, H_kv * W_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, H_kv * W_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention
        scale = torch.sqrt(torch.tensor(self.head_dim, dtype=q.dtype, device=q.device))
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(B, H_q * W_q, C_q)
        
        # Reshape back to spatial
        out = out.permute(0, 2, 1).view(B, C_q, H_q, W_q)
        
        # Residual + Norm (Norm applied on flattened then reshaped? LayerNorm works on last dim usually.
        # Let's apply norm on the flattened sequence for stability, then reshape back)
        # Actually, standard practice is to norm the features. Let's norm the flattened output.
        out_flat = out.flatten(2).permute(0, 2, 1)
        out_flat = self.norm(x_q.flatten(2).permute(0, 2, 1) + self.out_proj(out_flat))
        
        # FFN
        ffn_out = self.ffn(out_flat)
        out_flat = self.norm_ffn(out_flat + ffn_out)
        
        # Reshape back
        out_flat = out_flat.permute(0, 2, 1).view(B, C_q, H_q, W_q)
        
        return out_flat

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Backbone A: EfficientNet B0 (Strong semantic, ~7.8M params)
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # Backbone B: RegNet Y 400MF (Different family, efficient, ~6.4M params)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Backbone C: MobileNetV3 Small (Lightweight, different receptive field, ~2.5M params)
        self.backbone_c = TorchVision("mobilenet_v3_small", in_channels=3).to(device)
        
        # We need to extract intermediate features for cross-attention.
        # EfficientNet B0: features is a Sequential of 8 blocks.
        # RegNet Y: features is a Sequential of 5 blocks.
        # MobileNetV3: features is a Sequential of 19 blocks.
        
        # To keep it simple and robust, we will extract the *last* feature map from each backbone's feature extractor
        # (before the global pool) and perform cross-attention between them.
        # Then we pool the result and concatenate with the pooled features from all backbones.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions of the *last* feature maps
            # EfficientNet B0: features[-1] output
            # RegNet Y: features[-1] output
            # MobileNetV3: features[-1] output
            
            # We need to get the feature maps, not the pooled vectors.
            # The TorchVision wrapper returns the output of the truncated sequential.
            # For EfficientNet, the truncated model (truncate=1) removes the head, so it returns the feature map?
            # No, `adaptive_pool_flatten` is used in the model to improve.
            # In the model to improve, `backbone_a` is used with `adaptive_pool_flatten`.
            # This implies the truncated model returns a 4D tensor (feature map) or 2D (pooled).
            # EfficientNet's `features` is a Sequential. If we truncate 1 layer (the head), we get the feature map.
            # So `self.backbone_a(dummy)` returns a 4D tensor (B, C, H, W).
            
            f_a = self.backbone_a(dummy)
            f_b = self.backbone_b(dummy)
            f_c = self.backbone_c(dummy)
            
            # Ensure they are 4D
            if f_a.dim() == 2: f_a = f_a.unsqueeze(-1).unsqueeze(-1)
            if f_b.dim() == 2: f_b = f_b.unsqueeze(-1).unsqueeze(-1)
            if f_c.dim() == 2: f_c = f_c.unsqueeze(-1).unsqueeze(-1)
            
            # Interpolate all to a common size for cross-attention?
            # Or just use the native sizes. Cross-attention handles different spatial sizes.
            # Let's use the native sizes.
            
            C_a, H_a, W_a = f_a.shape[1], f_a.shape[2], f_a.shape[3]
            C_b, H_b, W_b = f_b.shape[1], f_b.shape[2], f_b.shape[3]
            C_c, H_c, W_c = f_c.shape[1], f_c.shape[2], f_c.shape[3]
            
            # Cross Attention 1: A (query) attends to B (key/value)
            # Output dim is C_a
            self.cross_attn_ab = SpatialCrossAttention(C_a, C_b, num_heads=4, dropout=dropout_prob)
            
            # Cross Attention 2: C (query) attends to A (key/value) - Cascaded
            # Output dim is C_c
            self.cross_attn_ca = SpatialCrossAttention(C_c, C_a, num_heads=4, dropout=dropout_prob)
            
            # Pooled features for final classification
            dim_a_pooled = C_a
            dim_b_pooled = C_b
            dim_c_pooled = C_c
            
            # Final Classifier Input: Pooled A, Pooled B, Pooled C
            # We also include the pooled result of the cross-attention?
            # Let's keep it simple: Concatenate pooled features from all 3 backbones.
            # The cross-attention modifies the feature maps, but we pool the *original* features for the classifier?
            # No, that defeats the purpose.
            # Let's pool the *output* of the cross-attention blocks and concatenate with the pooled features of the "target" backbones.
            
            # Output of cross_attn_ab is (B, C_a, H_a, W_a). Pool it -> (B, C_a)
            # Output of cross_attn_ca is (B, C_c, H_c, W_c). Pool it -> (B, C_c)
            # We also pool the original f_b -> (B, C_b)
            
            fused_dim = C_a + C_b + C_c
            
            self.classifier = nn.Sequential(
                nn.Linear(fused_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(256, num_classes)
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
        
        # Extract feature maps
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)
        f_c = self.backbone_c(x)
        
        # Ensure 4D
        if f_a.dim() == 2: f_a = f_a.unsqueeze(-1).unsqueeze(-1)
        if f_b.dim() == 2: f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        if f_c.dim() == 2: f_c = f_c.unsqueeze(-1).unsqueeze(-1)
        
        if is_probing:
            # Return concatenated pooled features
            p_a = adaptive_pool_flatten(f_a)
            p_b = adaptive_pool_flatten(f_b)
            p_c = adaptive_pool_flatten(f_c)
            return torch.cat([p_a, p_b, p_c], dim=1)
        
        # Cross Attention
        # A' = Attention(A, B)
        f_a_ctx = self.cross_attn_ab(f_a, f_b)
        
        # C' = Attention(C, A)  (Note: using original A as key/value for simplicity, or A'? Let's use A')
        f_c_ctx = self.cross_attn_ca(f_c, f_a_ctx)
        
        # Pool
        p_a_ctx = adaptive_pool_flatten(f_a_ctx)
        p_b = adaptive_pool_flatten(f_b)
        p_c_ctx = adaptive_pool_flatten(f_c_ctx)
        
        # Fuse
        fused = torch.cat([p_a_ctx, p_b, p_c_ctx], dim=1)
        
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