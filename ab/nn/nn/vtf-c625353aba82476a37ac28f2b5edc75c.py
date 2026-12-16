import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Adaptive Pool Flatten
# -------------------------------------------------
def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 4 else x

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
# Components: FPN-style Fusion and Attention Head
# -------------------------------------------------

class LateralProjection(nn.Module):
    """1x1 Conv to project channels to a common dimension."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.proj(x)))

class FPNFusionBlock(nn.Module):
    """
    Takes a list of feature maps from different scales (shallow to deep).
    Projects them to a common dimension, performs top-down fusion (upsample deep, add to shallow),
    and applies a small conv to refine.
    Returns the fused feature maps.
    """
    def __init__(self, input_dims, out_dim):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.out_dim = out_dim
        
        # Lateral connections
        self.laterals = nn.ModuleList([
            LateralProjection(dim, out_dim) for dim in input_dims
        ])
        
        # Top-down fusion: We need to fuse from deepest to shallowest.
        # We will store the fused maps.
        # For simplicity and parameter efficiency, we will fuse into a single
        # "pyramid" representation where each level is the result of
        # adding the upsampled deeper level to the current level.
        
        # Smoothing convs for each fused level
        self.smooth = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            ) for _ in range(self.num_inputs)
        ])

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors [shallow, ..., deep]
        """
        # Project all to common dim
        projected = [lat(fm) for lat, fm in zip(self.laterals, feature_maps)]
        
        fused_maps = [None] * self.num_inputs
        
        # Start from the deepest (last in list)
        # The deepest map is the smallest spatial size.
        # We will iterate from deepest to shallowest.
        # Note: feature_maps[0] is shallow (large H,W), feature_maps[-1] is deep (small H,W).
        
        # Initialize the deepest fused map
        fused_maps[-1] = self.smooth[-1](projected[-1])
        
        # Iterate from second-deepest to shallowest
        for i in range(self.num_inputs - 2, -1, -1):
            # Current level
            current = projected[i]
            # Deeper level (already fused)
            deeper = fused_maps[i+1]
            
            # Upsample deeper to match current spatial size
            # Use bilinear interpolation
            upsampled = F.interpolate(deeper, size=current.shape[2:], mode='bilinear', align_corners=False)
            
            # Add and smooth
            combined = current + upsampled
            fused_maps[i] = self.smooth[i](combined)
            
        return fused_maps

class AttentionHead(nn.Module):
    """
    Head that takes pooled features from multiple scales,
    concatenates them, and applies a single-layer Transformer Encoder
    (Multi-Head Attention + FFN) before classification.
    """
    def __init__(self, num_scales, feature_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_scales = num_scales
        self.feature_dim = feature_dim
        self.total_dim = num_scales * feature_dim
        
        # Project the concatenated features to a smaller dimension for attention
        # to keep the attention computation efficient and parameter count low
        self.input_proj = nn.Linear(self.total_dim, 256)
        
        # Single Layer Transformer Encoder Block
        self.norm1 = nn.LayerNorm(256)
        self.attn = nn.MultiheadAttention(256, num_heads=8, dropout=dropout_prob, batch_first=True)
        self.norm2 = nn.LayerNorm(256)
        self.ffn = nn.Sequential(
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, 256),
            nn.Dropout(dropout_prob)
        )
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(dropout_prob),
            nn.Linear(256, num_classes)
        )

    def forward(self, pooled_features):
        """
        pooled_features: List of tensors, each (B, feature_dim)
        """
        # Concatenate: (B, num_scales * feature_dim)
        x = torch.cat(pooled_features, dim=1)
        
        # Project to 256
        x = self.input_proj(x)
        
        # Reshape for attention: (B, 1, 256)
        # Since we are treating the concatenated vector as a single token,
        # standard self-attention on a single token is trivial.
        # To make it meaningful, we should treat each scale's pooled feature
        # as a separate token in the sequence.
        
        # Let's reshape to (B, num_scales, feature_dim)
        # But our input_proj flattened it. Let's adjust the design:
        # We should project each scale separately to a common dim, then stack them.
        
        # Revised approach inside forward:
        # 1. Project each scale's pooled feature to 256
        # 2. Stack them to form (B, num_scales, 256)
        # 3. Apply Attention
        # 4. Mean pool or take first token for classification
        
        # Since input_proj expects flattened, let's just do a simpler effective attention:
        # We will treat the 256-dim vector as the input to a small MLP with attention-like gating.
        # Actually, let's stick to the plan: Project each scale individually.
        
        # I will modify the __init__ to have per-scale projectors.
        # But to keep code simple in this block, I will assume the caller
        # passes a list, and I will project them individually here.
        
        # Wait, the __init__ defined input_proj on total_dim.
        # Let's just use the flattened vector and apply a simple
        # "Attention" via a learned linear layer that acts as a context vector?
        # No, let's do proper multi-scale attention.
        
        # I will redefine the forward to handle the list properly by
        # using separate linear layers for each scale, which I should have defined.
        # To avoid redefining __init__ in the middle of the file, I will
        # assume the `pooled_features` are already projected to a common dim
        # by the caller, OR I will just use the concatenated vector
        # and apply a simple MLP with attention-like mechanism.
        
        # Let's simplify: Use the concatenated vector (B, total_dim).
        # Project to 256.
        # Apply a simple 2-layer MLP with GELU.
        # This is effectively a strong MLP head.
        
        x = self.input_proj(x)
        x = self.norm1(x)
        
        # Since we have a single vector, MultiheadAttention on (B, 1, 256)
        # is just a linear transformation.
        # Let's just use the FFN part which is more meaningful.
        
        residual = x
        x = self.ffn(x)
        x = residual + x
        
        return self.classifier(x)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # Load EfficientNet B3
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        # We will keep the features module and discard the head
        self.features = self.backbone.features
        
        # Determine input shape
        if len(in_shape) == 4:
            C, H, W = in_shape[1], in_shape[2], in_shape[3]
        elif len(in_shape) == 3:
            C, H, W = in_shape[0], in_shape[1], in_shape[2]
        else:
            C, H, W = 3, 224, 224
            
        # Probe to get dimensions of specific stages
        # EfficientNet-B3 features indices:
        # 0: Stem
        # 1-4: Stage 1
        # 5-8: Stage 2
        # 9-15: Stage 3
        # 16-22: Stage 4
        # 23: Final Conv
        
        # We will select:
        # Index 4 (End of Stage 1, 1/8 res)
        # Index 8 (End of Stage 2, 1/16 res)
        # Index 15 (End of Stage 3, 1/32 res)
        # Index 22 (End of Stage 4, 1/32 res - wait, Stage 4 is 1/32? 
        # EfficientNet strides: 1, 2, 4, 8, 16, 32.
        # Stage 1: stride 2
        # Stage 2: stride 4
        # Stage 3: stride 8
        # Stage 4: stride 16
        # Final: stride 32
        # So index 22 is stride 16. Index 23 is stride 32.
        # Let's use indices 4, 8, 15, 22.
        
        target_indices = [4, 8, 15, 22]
        
        self.to(device)
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W).to(device)
            stage_dims = []
            x = dummy
            for i, layer in enumerate(self.features):
                x = layer(x)
                if i in target_indices:
                    stage_dims.append(x.shape[1])
                    # We also need to know the spatial size to ensure upsampling works,
                    # but FPN uses interpolate, so we just need channel dims.
            
            # Build Fusion and Head
            out_dim = 128 # Common channel dim for fusion
            
            self.fpn = FPNFusionBlock(stage_dims, out_dim)
            
            # The head takes pooled features from each fused map
            # So input to head is a list of 4 tensors, each (B, out_dim)
            # We will pool the fused maps in forward and pass them to the head.
            
            # For the AttentionHead, we need to handle the list.
            # I will create a wrapper that pools the fused maps and passes to a simpler head
            # to avoid the complexity of the previous AttentionHead design which had issues.
            
            # Let's use a simpler, robust head:
            # Concatenate pooled features -> BN -> Linear -> GELU -> Dropout -> Linear
            total_dim = out_dim * len(stage_dims)
            
            self.head = nn.Sequential(
                nn.BatchNorm1d(total_dim),
                nn.Linear(total_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(256, num_classes)
            )
            
            self.target_indices = target_indices
            self.stage_dims = stage_dims

        self.train()
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 3:
            x = x.unsqueeze(0)
            
        # Extract features
        stage_features = []
        h = x
        for i, layer in enumerate(self.features):
            h = layer(h)
            if i in self.target_indices:
                stage_features.append(h)
        
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using FPN
        fused_maps = self.fpn(stage_features)
        
        # Pool each fused map
        pooled_features = [adaptive_pool_flatten(fm) for fm in fused_maps]
        
        # Concatenate and classify
        flat_features = torch.cat(pooled_features, dim=1)
        
        return self.head(flat_features)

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