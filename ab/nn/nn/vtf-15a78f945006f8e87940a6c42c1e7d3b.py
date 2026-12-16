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
    return x.flatten(1) if x.ndim > 4 else x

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
# New Architecture Components: Dual-Backbone Gated Multi-Scale Fusion
# -------------------------------------------------

class ChannelAttention(nn.Module):
    """
    SE-style channel attention to re-weight feature channels.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.GELU(),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class GatedStageFusion(nn.Module):
    """
    Takes a list of 4D feature maps from different scales.
    1. Projects each to a common dimension.
    2. Applies channel attention to each.
    3. Learns a scalar gate for each stage (softmax over stages).
    4. Computes a weighted sum of the attended maps.
    5. Pools and classifies.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_stages = len(input_dims)
        self.input_dims = input_dims
        self.out_dim = out_dim

        # Projectors: 1x1 conv to out_dim
        self.projectors = nn.ModuleList()
        self.attentions = nn.ModuleList()
        
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.attentions.append(ChannelAttention(out_dim))
        
        # Gating mechanism: Learnable logit per stage
        # We use a simple linear layer from a global descriptor to generate gates,
        # or just learnable parameters. Learnable parameters are safer for 1-epoch training.
        self.gates = nn.Parameter(torch.zeros(self.num_stages))

        # Fusion head
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.BatchNorm1d(out_dim // 2),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C, H, W)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        # Use the largest spatial dimension as the target for alignment
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        attended_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions (largest)
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = nn.functional.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Apply channel attention
            attended = self.attentions[i](proj)
            
            attended_maps.append(attended)
        
        # Stack: (N, B, C, H, W)
        stacked = torch.stack(attended_maps, dim=0)
        
        # Compute gates: softmax over the N dimension
        # gates: (N,) -> (N, 1, 1, 1, 1)
        gate_weights = torch.softmax(self.gates, dim=0).view(-1, 1, 1, 1, 1)
        
        # Weighted sum: (B, C, H, W)
        fused = (stacked * gate_weights).sum(dim=0)
        
        # Global Average Pooling
        pooled = nn.functional.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        
        return self.head(pooled)

# -------------------------------------------------
# Net (Multi-Scale Gated Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # Use EfficientNet B3 as primary backbone for multi-scale features.
        # Use RegNet-Y-400MF as secondary backbone for complementary global features.
        
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])
        
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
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
            
            # Extract features from specific stages of EfficientNet B3
            stage_features = []
            x = dummy
            target_indices = [4, 8, 14, 23]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Extract global features from RegNet-Y-400MF
            # RegNet-Y-400MF output is a 4D tensor (B, C, H, W) after the final conv
            # We pool it to a 2D vector and then expand to 4D for the fusion module
            # However, the fusion module expects 4D maps.
            # Let's create a dummy 4D map from the pooled features to maintain the interface,
            # or better, just use the spatial features if available.
            # RegNet-Y-400MF in torchvision usually returns (B, C, H, W) if head is removed.
            # Let's check the shape.
            f_b = self.backbone_b(dummy)
            
            if f_b.dim() == 4:
                # It is a feature map. We can use it directly.
                # We might want to resize it to match the largest stage of A for consistency,
                # but the fusion module handles resizing.
                stage_features.append(f_b)
            else:
                # If it's already flattened (unlikely for RegNet with head removed),
                # we reshape it to a 1x1 map.
                b, c = f_b.shape
                stage_features.append(f_b.view(b, c, 1, 1))
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 256
            
            self.fusion_head = GatedStageFusion(
                input_dims=dims,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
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
        
        # Extract multi-scale features from Backbone A (EfficientNet B3)
        stage_features = []
        h = x
        target_indices = [4, 8, 14, 23]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        # Extract global features from Backbone B (RegNet-Y-400MF)
        f_b = self.backbone_b(x)
        
        if f_b.dim() == 4:
            stage_features.append(f_b)
        else:
            b, c = f_b.shape
            stage_features.append(f_b.view(b, c, 1, 1))
            
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using Gated Pyramid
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