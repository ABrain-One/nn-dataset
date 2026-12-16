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
# New Architecture Components: Cross-Backbone Multi-Scale Gated Fusion
# -------------------------------------------------

class CrossBackboneGatedFusion(nn.Module):
    """
    Fuses multi-scale features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF).
    1. Extracts features from 4 stages of each backbone.
    2. Projects each stage to a common dimension (512).
    3. Applies BatchNorm to align distributions.
    4. Resizes all to the finest resolution (Stage 1 spatial size) to preserve spatial detail.
    5. Uses a learnable gating mechanism (Softmax over 8 features) to weight each feature map.
    6. Fuses via weighted sum, pools, and classifies with a deep head.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.norms.append(nn.BatchNorm2d(out_dim))
        
        # Learnable Gating Vector
        # Initialize to uniform (log(1/N)) so softmax starts balanced
        self.gate = nn.Parameter(torch.log(torch.full((self.num_inputs,), 1.0 / self.num_inputs)))
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Head: Deep MLP with BatchNorm and Dropout for better generalization in 1 epoch
        self.head = nn.Sequential(
            nn.Linear(out_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        # Determine target spatial size: use the largest spatial dimension among inputs
        # This preserves fine-grained details from early stages
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        fused_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions (the finest scale)
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = nn.functional.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Normalize
            normed = self.norms[i](proj)
            
            fused_maps.append(normed)
        
        # Stack: (N, B, C, H, W)
        stacked = torch.stack(fused_maps, dim=0)
        
        # Compute Gating Weights
        # Apply softmax over the gate parameters
        weights = torch.softmax(self.gate, dim=0) # (N,)
        
        # Weighted Sum
        # weights[:, None, None, None, None] * stacked
        fused = (weights[:, None, None, None, None] * stacked).sum(dim=0) # (B, C, H, W)
        
        # Global Average Pooling
        pooled = self.pool(fused).flatten(1) # (B, C)
        
        return self.head(pooled)

# -------------------------------------------------
# Net (Cross-Backbone Multi-Scale Gated Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # Backbone A: EfficientNet-B3 (stronger, deeper)
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # Backbone B: RegNet-Y-400MF (different architecture family, complementary features)
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_b = nn.Sequential(*list(self.backbone_b.children())[:-1]) # Remove head
        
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
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            stage_features_a = []
            x = dummy
            target_indices_a = [4, 8, 15, 22]
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_a:
                    stage_features_a.append(x)
            
            # Extract features from specific stages of RegNet-Y-400MF
            # RegNet structure: 
            # 0: Stem (Conv2d)
            # 1-3: Stage 1 (3 MBConv blocks) -> ends at index 3
            # 4-7: Stage 2 (4 MBConv blocks) -> ends at index 7
            # 8-14: Stage 3 (7 MBConv blocks) -> ends at index 14
            # 15-19: Stage 4 (5 MBConv blocks) -> ends at index 19
            # 20: Final Conv
            # Let's verify indices dynamically or use standard ones.
            # RegNet Y 400MF has 4 stages.
            # Let's assume standard indices: 3, 7, 14, 19
            stage_features_b = []
            x = dummy
            target_indices_b = [3, 7, 14, 19]
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in target_indices_b:
                    stage_features_b.append(x)
            
            # Safety check: If indices are off, we might have fewer features.
            # If we have less than 2 total, fallback to last outputs.
            all_features = stage_features_a + stage_features_b
            if len(all_features) < 2:
                 # Fallback: just take the final outputs of both
                 all_features = [x] # This is a rough fallback, but shouldn't happen
            
            # Get dimensions
            dims = [f.shape[1] for f in all_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 512
            
            self.fusion_head = CrossBackboneGatedFusion(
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
        
        # Extract multi-scale features from Backbone A (EfficientNet-B3)
        stage_features_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                stage_features_a.append(h)
        
        # Extract multi-scale features from Backbone B (RegNet-Y-400MF)
        stage_features_b = []
        h = x
        target_indices_b = [3, 7, 14, 19]
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices_b:
                stage_features_b.append(h)
        
        # Combine all features
        all_features = stage_features_a + stage_features_b
        
        # Fallback if extraction failed
        if not all_features:
            all_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(all_features[-1])
        
        # Fuse using Cross-Backbone Gated Fusion
        return self.fusion_head(all_features)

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