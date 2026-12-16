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
# New Architecture Components
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    """
    Performs cross-attention between two feature vectors.
    This allows the features from one backbone to modulate the other.
    """
    def __init__(self, dim_a, dim_b, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_a // num_heads
        
        # Projection layers for Query (from A), Key (from B), Value (from B)
        self.q_proj = nn.Linear(dim_a, dim_a)
        self.k_proj = nn.Linear(dim_b, dim_a)
        self.v_proj = nn.Linear(dim_b, dim_a)
        
        # Output projection
        self.out_proj = nn.Linear(dim_a, dim_a)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim_a)

    def forward(self, x_a, x_b):
        """
        x_a: (B, dim_a)
        x_b: (B, dim_b)
        Returns: (B, dim_a)
        """
        B = x_a.shape[0]
        
        # Project to query, key, value
        q = self.q_proj(x_a)
        k = self.k_proj(x_b)
        v = self.v_proj(x_b)
        
        # Reshape for multi-head attention
        # (B, dim) -> (B, num_heads, head_dim)
        q = q.view(B, self.num_heads, self.head_dim)
        k = k.view(B, self.num_heads, self.head_dim)
        v = v.view(B, self.num_heads, self.head_dim)
        
        # Scaled Dot Product Attention
        # (B, H, D) x (B, H, D) -> (B, H, D)
        # Since we only have one "token" (the pooled feature) from each, 
        # standard attention with single token is just a weighted sum, but 
        # the projections allow for non-linear interaction.
        # Actually, for single token vectors, attention is trivial (weight is 1).
        # To make it non-trivial, we treat the pooled features as a sequence of length 1?
        # No, that's just a linear transformation.
        
        # Let's interpret "Cross Attention" differently for pooled vectors:
        # We treat the pooled vector as a distribution over a small virtual sequence?
        # Or simpler: We use a bilinear interaction followed by MLP.
        # But the prompt asks for "cross-attention". 
        # If we have single vectors, cross-attention is effectively a bilinear layer + linear.
        # Let's implement it as: Attention(Q, K, V) where Q, K, V are (B, 1, D).
        
        q = q.unsqueeze(1) # (B, 1, H*D) -> wait, reshape first
        # Let's redo reshape properly
        q = q.view(B, 1, self.num_heads, self.head_dim)
        k = k.view(B, 1, self.num_heads, self.head_dim)
        v = v.view(B, 1, self.num_heads, self.head_dim)
        
        # Attention scores: (B, H, 1, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Context: (B, H, 1, D)
        context = torch.matmul(attn_weights, v)
        
        # Merge heads: (B, H, 1, D) -> (B, 1, H*D) -> (B, H*D)
        context = context.squeeze(1)
        context = context.view(B, -1)
        
        out = self.out_proj(context)
        out = self.dropout(out)
        out = self.norm(x_a + out) # Residual connection
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttention_MultiBackbone"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet B3 (Strong semantic features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNet Y 400MF (Different architecture family, efficient)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Backbone C: MobileNetV2 (Lightweight, different receptive field characteristics)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # We need to know the feature dimensions to build the fusion.
        # We will infer them dynamically.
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
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]

        # Build Fusion Modules
        # Cross-Attention 1: A attends to B
        # Ensure dim_a is divisible by num_heads (4)
        # EfficientNet B3 feature dim is typically 1536. 1536 / 4 = 384. OK.
        # RegNet Y 400MF feature dim is typically 1920. 
        # MobileNetV2 feature dim is typically 1280.
        
        # We will project all to a common dimension for attention? 
        # Or just use the raw dims. 
        # CrossAttentionFusion expects dim_a to be divisible by heads.
        # Let's project all to 512 dims first to keep parameter count low and consistent.
        
        proj_dim = 512
        self.proj_a = nn.Linear(dim_a, proj_dim)
        self.proj_b = nn.Linear(dim_b, proj_dim)
        self.proj_c = nn.Linear(dim_c, proj_dim)
        
        # Cross Attention: A (query) attends to B (key/value)
        self.cross_attn_1 = CrossAttentionFusion(proj_dim, proj_dim, num_heads=4, dropout=dropout_prob)
        
        # Cross Attention: C (query) attends to A (key/value) - Chained interaction
        self.cross_attn_2 = CrossAttentionFusion(proj_dim, proj_dim, num_heads=4, dropout=dropout_prob)
        
        # Final Fusion: Concatenate processed features
        # A' (processed by attn with B), B, C' (processed by attn with A)
        # We also keep original B to ensure info isn't lost if attn fails? 
        # Let's just use the outputs of the attention modules and the raw B.
        # Actually, let's use:
        # out_a = CrossAttn(A, B)
        # out_c = CrossAttn(C, out_a)  # Cascaded
        # Final = [out_a, B, out_c]
        
        fused_dim = proj_dim * 3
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
        
        # Extract features
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        if is_probing:
            # Return raw concatenated features for dimension probing if needed, 
            # but our classifier is built in init, so probing isn't strictly needed 
            # for the classifier construction anymore. 
            # However, the original code used probing. 
            # Since we built the classifier in __init__ using dummy probes, 
            # we don't need to return probing features in forward for training.
            # But to be safe and consistent with potential external checks:
            return torch.cat([f_a, f_b, f_c], dim=1)

        # Project to common dimension
        p_a = self.proj_a(f_a)
        p_b = self.proj_b(f_b)
        p_c = self.proj_c(f_c)
        
        # Cross Attention Interactions
        # A' = Attention(A, B)
        p_a_ctx = self.cross_attn_1(p_a, p_b)
        
        # C' = Attention(C, A')
        p_c_ctx = self.cross_attn_2(p_c, p_a_ctx)
        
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