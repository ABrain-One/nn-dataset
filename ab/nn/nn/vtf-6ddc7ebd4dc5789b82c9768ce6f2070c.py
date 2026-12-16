import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Load and unwrap backbone
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        
        # Unwrap to remove head
        layers = []
        for name, module in self.m.named_children():
            if "aux" in name.lower():
                continue
            layers.append(module)
        self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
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
# New Architecture Components
# -------------------------------------------------

class ChannelSpatialAttention(nn.Module):
    """
    Combines channel attention (SE-like) and spatial attention (SE-Net style)
    to refine feature maps before fusion.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # Note: We flatten the spatial dims (H, W) to get (B, C)
        # The FC layers operate on C
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.GELU(),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid()
        )
        
        # Spatial Attention
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.spatial_act = nn.Sigmoid()

    def forward(self, x):
        # x is (B, C, H, W)
        
        # Channel Attention
        # avg_pool -> (B, C, 1, 1)
        # flatten(1) -> (B, C)
        avg_out = self.fc(self.avg_pool(x).flatten(1))
        # max_pool -> (B, C, 1, 1)
        # flatten(1) -> (B, C)
        max_out = self.fc(self.max_pool(x).flatten(1))
        
        # avg_out and max_out are (B, C)
        ch_attn = (avg_out + max_out) / 2
        
        # Reshape to (B, C, 1, 1) for broadcasting
        x = x * ch_attn.view(x.size(0), x.size(1), 1, 1)
        
        # Spatial Attention
        max_out = torch.max(x, dim=1, keepdim=True)[0]
        avg_out = x.mean(dim=1, keepdim=True)
        combined = torch.cat([max_out, avg_out], dim=1)
        sp_attn = self.spatial_act(self.spatial_conv(combined))
        x = x * sp_attn
        
        return x

class MultiScaleFusionHead(nn.Module):
    """
    Takes a list of feature maps from different scales.
    1. Projects each to a common channel dimension.
    2. Applies Channel-Spatial Attention to each.
    3. Upsamples all to the highest resolution (largest H,W).
    4. Fuses via a learned 1x1 convolution on the concatenated features.
    5. Pools and classifies.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Projectors to common out_dim
        self.projectors = nn.ModuleList([
            nn.Conv2d(dim, out_dim, kernel_size=1, bias=False) for dim in input_dims
        ])
        
        # Attention for each branch
        self.attentions = nn.ModuleList([
            ChannelSpatialAttention(out_dim) for _ in range(self.num_inputs)
        ])
        
        # Fusion: Concatenate all branches (after upsampling to max res) and project
        # Input to fusion conv is num_inputs * out_dim
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(self.num_inputs * out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Dropout2d(p=dropout_prob)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, feature_maps):
        # Determine target size (max H, W)
        H = max(fm.shape[2] for fm in feature_maps)
        W = max(fm.shape[3] for fm in feature_maps)
        
        processed = []
        for i, fm in enumerate(feature_maps):
            # Resize to target spatial dimensions
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = F.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            
            # Project
            proj = self.projectors[i](fm)
            
            # Attention
            attended = self.attentions[i](proj)
            
            processed.append(attended)
        
        # Concatenate along channel dimension
        fused_input = torch.cat(processed, dim=1)
        
        # Fuse
        fused = self.fusion_conv(fused_input)
        
        # Pool
        pooled = F.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        
        return self.classifier(pooled)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))
        num_classes = out_shape[0]

        # Load EfficientNet B3 backbone
        self.backbone = TorchVision("efficientnet_b3", truncate=1).to(device)
        
        # Infer dimensions and build head
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            # Determine input channels and size
            if len(in_shape) == 4:
                C, H, W = in_shape[1], in_shape[2], in_shape[3]
            elif len(in_shape) == 3:
                C, H, W = in_shape[0], in_shape[1], in_shape[2]
            else:
                C, H, W = 3, 224, 224
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # EfficientNet B3 structure (torchvision):
            # 0: Conv2d (Stem)
            # 1-4: MBConv (Stage 1)
            # 5-8: MBConv (Stage 2)
            # 9-15: MBConv (Stage 3)
            # 16-22: MBConv (Stage 4)
            # 23: Conv2d (Final projection)
            
            # We capture features at the end of stages 1, 2, 3, 4.
            # Indices: 4, 8, 15, 22.
            # Note: In some versions, the final conv (index 23) is part of the features.
            # We will capture indices 4, 8, 15, 22.
            
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone.m):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            out_dim = 256
            
            self.fusion_head = MultiScaleFusionHead(
                input_dims=dims,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
            )
            
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Extract multi-scale features
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone.m):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        return self.fusion_head(stage_features)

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