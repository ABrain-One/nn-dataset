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

class SpatialCrossAttention(nn.Module):
    """
    Cross-attention where Query comes from one spatial feature map (Q) 
    and Key/Value come from another (KV).
    This allows the fine-grained features to "look at" the coarse features 
    or vice versa, preserving spatial structure.
    """
    def __init__(self, dim_q, dim_kv, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_q // num_heads
        
        # Projections
        self.q_proj = nn.Conv2d(dim_q, dim_q, kernel_size=1)
        self.k_proj = nn.Conv2d(dim_kv, dim_q, kernel_size=1)
        self.v_proj = nn.Conv2d(dim_kv, dim_q, kernel_size=1)
        
        self.out_proj = nn.Conv2d(dim_q, dim_q, kernel_size=1)
        self.norm = nn.LayerNorm(dim_q) # Applied on flattened spatial dims? 
        # Actually, LayerNorm on (B, C, H, W) is tricky. 
        # Let's apply LayerNorm on the flattened spatial dims after attention, 
        # or just use GroupNorm/BatchNorm? 
        # Standard Vision Transformers use LayerNorm on the token sequence.
        # Here we have (B, C, H, W). We can reshape to (B, H*W, C), apply LN, then reshape back.
        
        self.dropout = nn.Dropout(dropout)
        self.dim_q = dim_q

    def forward(self, q, kv):
        """
        q: (B, C_q, H, W)
        kv: (B, C_kv, H_kv, W_kv)
        Returns: (B, C_q, H, W)
        """
        B, C, H, W = q.shape
        H_kv, W_kv = kv.shape[2], kv.shape[3]
        
        # Interpolate KV to match Q spatial size if needed? 
        # Or just let attention handle different sizes?
        # Attention requires K and V to have the same spatial dims as each other, 
        # but Q can be different? 
        # Standard MHA: Q (B, H, N_q, D), K (B, H, N_kv, D).
        # So we can have different spatial sizes.
        
        # Project
        q_proj = self.q_proj(q) # (B, C, H, W)
        k_proj = self.k_proj(kv) # (B, C, H_kv, W_kv)
        v_proj = self.v_proj(kv) # (B, C, H_kv, W_kv)
        
        # Reshape to (B, H, N, D)
        # Q: (B, C, H, W) -> (B, H, H*W, D)
        q_r = q_proj.permute(0, 2, 3, 1).reshape(B, H * W, C)
        q_r = q_r.view(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # (B, Heads, N_q, D)
        
        # K: (B, C, H_kv, W_kv) -> (B, H, H_kv*W_kv, D)
        k_r = k_proj.permute(0, 2, 3, 1).reshape(B, H_kv * W_kv, C)
        k_r = k_r.view(B, H_kv * W_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # V: same as K
        v_r = v_proj.permute(0, 2, 3, 1).reshape(B, H_kv * W_kv, C)
        v_r = v_r.view(B, H_kv * W_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention
        scale = torch.sqrt(torch.tensor(self.head_dim, dtype=q_r.dtype, device=q_r.device))
        attn = torch.matmul(q_r, k_r.transpose(-2, -1)) / scale # (B, Heads, N_q, N_kv)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, v_r) # (B, Heads, N_q, D)
        
        # Merge heads
        out = out.permute(0, 2, 1, 3).reshape(B, H * W, C)
        out = self.out_proj(out.permute(0, 3, 1, 2).reshape(B, C, H, W))
        
        # Residual + Norm
        # Apply LayerNorm on the flattened spatial dims
        out_norm = out.permute(0, 2, 3, 1).reshape(B, H * W, C)
        out_norm = self.norm(out_norm)
        out_norm = out_norm.reshape(B, C, H, W).permute(0, 2, 3, 1).reshape(B, H*W, C) # Wait, permute back to BCHW for residual
        # Actually, let's keep it simple:
        # Residual connection
        residual = q # (B, C, H, W)
        # out is (B, C, H, W)
        # We need to add them.
        # But we applied LN to the flattened out. Let's just add the raw out to residual.
        # The LN is just for stability.
        final = residual + out
        
        return final

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Backbone A: EfficientNet B2 (Strong semantic, multi-scale features available)
        # We will extract features from multiple stages of EfficientNet.
        # EfficientNet B2 structure:
        # features: Sequential of 8 blocks.
        # We want features from Stage 2 (block 1), Stage 3 (block 3), Stage 4 (block 5), Stage 5 (block 7).
        # Channels: 16, 24, 40, 112, 320? 
        # Let's verify with a dummy pass.
        
        self.backbone_a = torchvision.models.efficientnet_b2(weights="DEFAULT")
        
        # Backbone B: RegNet Y 400MF (Different family, efficient)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # We need to probe dimensions to build the fusion head.
        self.infer_dimensions(in_shape, out_shape[0], dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 256, 256).to(self.device)
            
            # Extract multi-scale features from EfficientNet B2
            # We run the forward pass manually to capture intermediate outputs.
            # EfficientNet features:
            # Block 0: 3x3 stride 2 (Stem)
            # Block 1: 3x3 stride 1 (Stage 1)
            # Block 2: 3x3 stride 2 (Stage 2)
            # Block 3: 3x3 stride 1 (Stage 3)
            # Block 4: 5x5 stride 2 (Stage 4)
            # Block 5: 5x5 stride 1 (Stage 5)
            # Block 6: 5x5 stride 2 (Stage 6)
            # Block 7: 5x5 stride 1 (Stage 7)
            
            # We want features after Block 1 (Stage 1/2 boundary?), 3, 5, 7.
            # Let's just take outputs after indices 1, 3, 5, 7.
            
            feats = []
            x = dummy
            for i, layer in enumerate(self.backbone_a.features):
                x = layer(x)
                if i in [1, 3, 5, 7]:
                    feats.append(x)
            
            # Get RegNet features (pooled)
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]
            
            # Get dimensions of EfficientNet features
            dims_a = [f.shape[1] for f in feats]
            # Spatial sizes are also important for attention.
            # We will interpolate all EfficientNet features to the size of the finest one (index 7) 
            # or just use them as is? 
            # Cross-attention can handle different spatial sizes.
            
            # Build Fusion Head
            # We will project the pooled RegNet feature to a vector, 
            # and use it to modulate the multi-scale EfficientNet features?
            # Or use Spatial Cross-Attention where RegNet (pooled) is not spatial.
            
            # Let's try a different fusion:
            # 1. Pool EfficientNet features to 1x1.
            # 2. Project to common dim.
            # 3. Use the RegNet pooled feature as a "global context" vector.
            # 4. Use a Gated Fusion or Cross-Attention (vector-vector) to combine.
            
            # But we want to use the "Multi-Scale" idea.
            # Let's keep the spatial features from EfficientNet.
            # We will interpolate all EfficientNet features to the size of the finest feature (index 7).
            # Then we have 4 feature maps of the same size.
            # We can sum them? Or use a small CNN to fuse them?
            # Let's use a 1x1 Conv to project each to 128 channels, sum them, then pool.
            
            # This is a "Feature Pyramid" style fusion.
            
            # 1. Project each EfficientNet feature to 128 channels.
            self.proj_a = nn.ModuleList([
                nn.Conv2d(dim, 128, kernel_size=1) for dim in dims_a
            ])
            
            # 2. Fuse the 4 feature maps (after projection) by summing them.
            # 3. Pool the fused map to 1x1.
            # 4. Concatenate with RegNet pooled feature.
            # 5. Classify.
            
            # This is simple but effective for multi-scale.
            # To make it "essentially new", let's add a Cross-Attention between the fused EfficientNet features 
            # and the RegNet features?
            # But RegNet is pooled (vector).
            
            # Let's try:
            # 1. Fuse EfficientNet multi-scale features into a single feature map (B, 128, H, W).
            # 2. Pool to (B, 128).
            # 3. RegNet feature is (B, dim_b).
            # 4. Project RegNet to 128.
            # 5. Concatenate: (B, 256).
            # 6. Classifier.
            
            # This is essentially Model 1/2/3 but with multi-scale EfficientNet.
            
            # Let's make it more complex:
            # Use Spatial Cross-Attention.
            # Query: The fused EfficientNet feature map (B, 128, H, W).
            # Key/Value: We need a spatial feature from RegNet? 
            # RegNet is a CNN, so it has spatial features too!
            # We can extract the last spatial feature from RegNet (before pooling).
            
            # Let's modify TorchVision to allow extracting the last spatial feature.
            # Or just use the pooled RegNet feature as a "global" query?
            
            # Let's stick to the "Gated Multi-Scale Fusion" from Design 2, 
            # but applied to EfficientNet stages + RegNet.
            
            # 1. Project each EfficientNet stage to 128 channels, pool to 1x1.
            # 2. Project RegNet to 128 channels, pool to 1x1.
            # 3. We have 5 vectors (4 from EffNet, 1 from RegNet).
            # 4. Gated Fusion: Compute weights for these 5 vectors, weighted sum.
            # 5. Classify.
            
            # This is distinct from simple concatenation.
            
            common_dim = 128
            self.projectors_a = nn.ModuleList([
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(dim, common_dim),
                    nn.GELU()
                ) for dim in dims_a
            ])
            
            self.projector_b = nn.Sequential(
                nn.Linear(dim_b, common_dim),
                nn.GELU()
            )
            
            # Gating Network
            # Input: 5 * common_dim
            # Output: 5 weights
            self.gate = nn.Sequential(
                nn.Linear(common_dim * 5, common_dim),
                nn.GELU(),
                nn.Linear(common_dim, 5),
                nn.Softmax(dim=-1)
            )
            
            # Classifier
            self.classifier = nn.Sequential(
                nn.Linear(common_dim, common_dim),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(common_dim, num_classes)
            )
            
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> None:
        x = self._norm4d(x).to(self.device)
        
        # Extract EfficientNet features
        feats = []
        h = x
        for i, layer in enumerate(self.backbone_a.features):
            h = layer(h)
            if i in [1, 3, 5, 7]:
                feats.append(h)
        
        # Extract RegNet feature
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        if is_probing:
            # Return a dummy vector of the correct size
            # 5 vectors of dim 128 -> 640
            return torch.zeros(x.shape[0], 640, device=x.device)
        
        # Project EfficientNet features
        proj_a = [self.projectors_a[i](feats[i]) for i in range(4)]
        
        # Project RegNet feature
        proj_b = self.projector_b(f_b)
        
        # Concatenate for gating
        all_feats = proj_a + [proj_b]
        cat_proj = torch.cat(all_feats, dim=1) # (B, 5 * 128)
        
        # Compute weights
        weights = self.gate(cat_proj) # (B, 5)
        
        # Weighted Sum
        weights = weights.unsqueeze(-1) # (B, 5, 1)
        proj_stack = torch.stack(all_feats, dim=1) # (B, 5, 128)
        
        fused = (proj_stack * weights).sum(dim=1) # (B, 128)
        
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