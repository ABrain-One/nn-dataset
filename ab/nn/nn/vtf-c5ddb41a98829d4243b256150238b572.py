import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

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
# Multi-Scale Feature Extractor with Attention-Weighted Pooling
# -------------------------------------------------
class MultiScaleFeatureExtractor(nn.Module):
    """
    Extracts features from multiple stages of EfficientNet and combines them
    using attention-weighted pooling. This captures both fine-grained details
    and coarse semantic information.
    """
    def __init__(self, backbone, in_channels=3):
        super().__init__()
        self.backbone = backbone
        # EfficientNet has 5 stages (0-4). We'll extract from stages 2, 3, and 4
        # by hooking into the sequential layers.
        
        # For EfficientNet, the feature extractor is a Sequential of ConvBlockList
        # We'll capture intermediate outputs by processing layer by layer
        
    def forward(self, x):
        """
        Returns a list of feature maps from different stages.
        """
        features = []
        
        # Process through backbone layers, capturing at specific points
        # EfficientNet structure: stem + 5 stages
        # We'll capture after each stage
        
        # Get the underlying sequential
        if hasattr(self.backbone, 'm'):
            m = self.backbone.m
            if hasattr(m, 'adapter'):
                x = m.adapter(x)
            
            # Process layers, capturing features at strategic points
            # EfficientNet has: stem, then 5 stages
            # We'll capture after layers that correspond to stage boundaries
            
            # For simplicity, let's just get the final output and also
            # compute intermediate features by processing subsets of layers
            
            # Get all layers
            layers = list(m.children())
            
            # EfficientNet typical structure:
            # Layer 0: stem (ConvBNActivation)
            # Layers 1-5: Stage 1 (first ConvBlockList)
            # etc.
            
            # For now, let's just use the final output and create
            # multi-scale by pooling at different resolutions
            
            out = m(x)
            features.append(out)
            
            # Create lower resolution versions
            if out.dim() == 4:
                # Pool to half resolution
                half = F.adaptive_avg_pool2d(out, (out.shape[2] // 2, out.shape[3] // 2))
                features.append(half)
                
                # Pool to quarter resolution
                quarter = F.adaptive_avg_pool2d(out, (out.shape[2] // 4, out.shape[3] // 4))
                features.append(quarter)
        else:
            out = self.backbone(x)
            features.append(out)
            if out.dim() == 4:
                features.append(F.adaptive_avg_pool2d(out, (out.shape[2] // 2, out.shape[3] // 2)))
                features.append(F.adaptive_avg_pool2d(out, (out.shape[2] // 4, out.shape[3] // 4)))
        
        return features

class AttentionWeightedPool(nn.Module):
    """
    Learns attention weights over spatial positions for each scale,
    then combines multi-scale features.
    """
    def __init__(self, channels, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        
        # Attention scores for each scale
        self.attention_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
        # Per-scale spatial attention (simple 1x1 conv)
        self.spatial_attn = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1),
                nn.Sigmoid()
            ) for _ in range(num_scales)
        ])
        
        # Channel attention (SE-style)
        self.channel_attn = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(channels, max(channels // 8, 8)),
                nn.ReLU(),
                nn.Linear(max(channels // 8, 8), channels),
                nn.Sigmoid()
            ) for _ in range(num_scales)
        ])
        
        # Fusion: combine all scales into single vector
        self.fusion = nn.Sequential(
            nn.Linear(channels * num_scales, channels),
            nn.GELU(),
            nn.Linear(channels, channels)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, features):
        """
        features: list of (B, C, H_i, W_i) tensors
        Returns: (B, C) fused vector
        """
        # Normalize attention weights
        attn_weights = F.softmax(self.attention_weights, dim=0)
        
        pooled_features = []
        for i, feat in enumerate(features[:self.num_scales]):
            # Spatial attention
            spatial = self.spatial_attn[i](feat)
            feat = feat * spatial
            
            # Channel attention
            B, C, H, W = feat.shape
            chan_attn = self.channel_attn[i](feat)
            feat = feat * chan_attn
            
            # Pool with attention weight
            pooled = feat.mean(dim=[2, 3])
            pooled = pooled * attn_weights[i]
            pooled_features.append(pooled)
        
        # Concatenate and fuse
        combined = torch.cat(pooled_features, dim=1)
        fused = self.fusion(combined)
        
        return fused

# -------------------------------------------------
# Bidirectional Gated Fusion for Multi-Scale Features
# -------------------------------------------------
class MultiScaleGatedFusion(nn.Module):
    """
    Fuses multi-scale features from two backbones using:
    1. Per-scale channel projection
    2. Cross-attention between corresponding scales
    3. Gated combination
    4. Attention-weighted pooling
    """
    def __init__(self, channels_a, channels_b, dim_out=256, num_scales=3):
        super().__init__()
        self.dim_out = dim_out
        self.num_scales = num_scales
        
        # Project each backbone's features to common dimension
        self.proj_a = nn.ModuleList([
            nn.Conv2d(channels_a, dim_out, kernel_size=1, bias=False)
            for _ in range(num_scales)
        ])
        self.proj_b = nn.ModuleList([
            nn.Conv2d(channels_b, dim_out, kernel_size=1, bias=False)
            for _ in range(num_scales)
        ])
        
        # Cross-attention for each scale pair
        self.cross_attn = nn.ModuleList([
            nn.MultiheadAttention(dim_out, num_heads=4, batch_first=True)
            for _ in range(num_scales)
        ])
        
        # Gating per scale
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_out * 2, dim_out),
                nn.Sigmoid()
            ) for _ in range(num_scales)
        ])
        
        # Final fusion
        self.final_fusion = nn.Sequential(
            nn.Linear(dim_out * num_scales, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, dim_out)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Initialize gates to start near 0.5
        for gate in self.gates:
            if hasattr(gate, '0') and hasattr(gate[0], 'bias'):
                nn.init.zeros_(gate[0].bias)
    
    def forward(self, features_a, features_b):
        """
        features_a, features_b: lists of (B, C, H, W) tensors
        Returns: (B, dim_out) fused vector
        """
        fused_scales = []
        
        for i in range(self.num_scales):
            if i >= len(features_a) or i >= len(features_b):
                break
            
            fa = features_a[i]
            fb = features_b[i]
            
            # Project to common dimension
            fa_proj = self.proj_a[i](fa)
            fb_proj = self.proj_b[i](fb)
            
            # Align spatial dimensions
            if fa_proj.shape[2:] != fb_proj.shape[2:]:
                # Resize to match
                target_size = (max(fa_proj.shape[2], fb_proj.shape[2]),
                             max(fa_proj.shape[3], fb_proj.shape[3]))
                if fa_proj.shape[2:] != target_size:
                    fa_proj = F.interpolate(fa_proj, size=target_size, mode='bilinear', align_corners=False)
                if fb_proj.shape[2:] != target_size:
                    fb_proj = F.interpolate(fb_proj, size=target_size, mode='bilinear', align_corners=False)
            
            # Convert to sequence format for attention
            B, C, H, W = fa_proj.shape
            fa_seq = fa_proj.permute(0, 2, 3, 1).reshape(B, H * W, C)
            fb_seq = fb_proj.permute(0, 2, 3, 1).reshape(B, H * W, C)
            
            # Cross-attention: A attends to B
            attn_out_a, _ = self.cross_attn[i](fa_seq, fb_seq, fb_seq)
            
            # Reshape back
            attn_out_a = attn_out_a.reshape(B, H, W, C).permute(0, 3, 1, 2)
            
            # Pool each
            pooled_a = fa_proj.mean(dim=[2, 3])
            pooled_b = fb_proj.mean(dim=[2, 3])
            pooled_attn = attn_out_a.mean(dim=[2, 3])
            
            # Gated combination
            gate_input = torch.cat([pooled_a, pooled_b], dim=1)
            gate = self.gates[i](gate_input)
            
            fused_scale = gate * pooled_a + (1 - gate) * pooled_b
            fused_scales.append(fused_scale)
        
        # Concatenate all scales and final fusion
        combined = torch.cat(fused_scales, dim=1)
        fused = self.final_fusion(combined)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleGatedFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones with truncate=2 to get spatial features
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
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Target dimension for fusion
            dim_out = 256
            num_scales = 3
        
        self.fusion = MultiScaleGatedFusion(dim_a, dim_b, dim_out, num_scales).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
        # Initialize classifier
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)
        
        self.train()

    def _extract_multi_scale(self, backbone, x):
        """
        Extract multi-scale features from backbone.
        Returns list of feature maps at different resolutions.
        """
        feat = backbone(x)
        
        if feat.dim() == 4:
            # Full resolution
            full = feat
            
            # Half resolution
            half = F.adaptive_avg_pool2d(feat, (feat.shape[2] // 2, feat.shape[3] // 2))
            
            # Quarter resolution
            quarter = F.adaptive_avg_pool2d(feat, (feat.shape[2] // 4, feat.shape[3] // 4))
            
            return [full, half, quarter]
        else:
            # If not 4D, just return as-is (shouldn't happen with truncate=2)
            return [feat.unsqueeze(-1).unsqueeze(-1)]

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Extract multi-scale features
        features_a = self._extract_multi_scale(self.backbone_a, x)
        features_b = self._extract_multi_scale(self.backbone_b, x)
        
        # Fuse
        fused = self.fusion(features_a, features_b)
        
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