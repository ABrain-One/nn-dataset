import torch
import torch.nn as nn
import torch.nn.functional as F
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
# New Architecture Components: Dual-Backbone Multi-Scale Fusion
# -------------------------------------------------

class DualScaleFusionHead(nn.Module):
    """
    Takes a list of feature maps from different stages of one backbone and a list from a second backbone.
    1. Projects each to a common dimension (out_dim).
    2. Aligns spatial dimensions to the largest map (preserves detail).
    3. Applies a lightweight SE-style channel attention to each map.
    4. Fuses via a learned weighted sum (gating over all stages from both backbones).
    5. Pools and classifies with a small MLP head.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        self.attentions = nn.ModuleList()
        
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            # Lightweight SE attention: GAP -> FC -> ReLU -> FC -> Sigmoid
            mid = max(out_dim // 16, 8)
            self.attentions.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(1),
                nn.Linear(out_dim, mid, bias=False),
                nn.GELU(),
                nn.Linear(mid, out_dim, bias=False),
                nn.Sigmoid()
            ))
        
        # Gating mechanism: Learnable logit per stage (across all backbones)
        # Initialized to zero (uniform weights) for stable start
        self.gates = nn.Parameter(torch.zeros(self.num_inputs))
        
        # Fusion head: BN -> Linear -> GELU -> Dropout -> Linear
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        # Use the largest spatial dimension as the target for alignment
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        processed_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions (largest)
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = F.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Apply channel attention
            attn = self.attentions[i](proj) # (B, out_dim)
            attn = attn.view(B, -1, 1, 1)
            attended = proj * attn
            
            processed_maps.append(attended)
        
        # Stack: (N, B, C, H, W)
        stacked = torch.stack(processed_maps, dim=0)
        
        # Compute gates: softmax over the N dimension
        # gates: (N,) -> (N, 1, 1, 1, 1)
        gate_weights = torch.softmax(self.gates, dim=0).view(-1, 1, 1, 1, 1)
        
        # Weighted sum: (B, C, H, W)
        fused = (stacked * gate_weights).sum(dim=0)
        
        # Global Average Pooling
        pooled = F.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        
        return self.head(pooled)

# -------------------------------------------------
# Net (Dual-Backbone Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # 1. EfficientNet-B3: Primary backbone, multi-scale features.
        # 2. RegNet-Y-400MF: Secondary backbone, complementary global features.
        
        # EfficientNet-B3: Remove head (last child is the classifier head)
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])
        
        # RegNet-Y-400MF: Use wrapper to remove head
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
            # Indices: 4 (End Stage 1), 8 (End Stage 2), 15 (End Stage 3), 22 (End Stage 4)
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Extract global features from RegNet-Y-400MF
            # RegNet-Y-400MF output after removing head is a 4D tensor (B, C, H, W)
            f_b = self.backbone_b(dummy)
            
            if f_b.dim() == 4:
                stage_features.append(f_b)
            else:
                # If it's already flattened (unlikely), reshape to 1x1
                b, c = f_b.shape
                stage_features.append(f_b.view(b, c, 1, 1))
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 256
            
            self.fusion_head = DualScaleFusionHead(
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
        target_indices = [4, 8, 15, 22]
        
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
        
        # Fuse using Dual-Backbone Gated Pyramid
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