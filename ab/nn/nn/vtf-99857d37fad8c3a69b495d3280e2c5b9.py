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
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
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
# New Architecture Components: Cross-Backbone Feature Pyramid Fusion
# -------------------------------------------------

class CrossBackbonePyramidFusion(nn.Module):
    """
    Fuses multi-scale features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF).
    
    Key Improvements over the model to improve:
    1. Uses a SECOND pretrained backbone (RegNet-Y-400MF) to add architectural diversity.
    2. Extracts features from 4 stages of EACH backbone (8 total streams).
    3. Uses a 2-level MLP head with BatchNorm and Dropout for better generalization.
    4. Uses learnable weighted sum (gating) over the 8 streams instead of simple averaging.
    5. Projects each stream to a common dimension before fusion.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
        
        # Learnable gating weights (softmax over stages)
        self.gate = nn.Parameter(torch.zeros(self.num_inputs))
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier with 2-level MLP
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        H = feature_maps[0].shape[2]
        W = feature_maps[0].shape[3]
        
        # Project and resize to common dimensions
        projected = []
        for i, fm in enumerate(feature_maps):
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = nn.functional.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            proj = self.projectors[i](fm)
            projected.append(proj)
        
        # Stack: (N, B, C, H, W)
        stacked = torch.stack(projected, dim=0)
        
        # Compute gating weights
        weights = torch.softmax(self.gate, dim=0)  # (N,)
        
        # Weighted sum: (B, C, H, W)
        fused = torch.einsum('n,nbchw->bchw', weights, stacked)
        
        # Global Average Pooling
        pooled = self.pool(fused).flatten(1)  # (B, C)
        
        return self.classifier(pooled)

# -------------------------------------------------
# Net (Cross-Backbone Multi-Scale Feature Pyramid Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet B3 as the primary backbone and RegNet-Y-400MF as the secondary backbone.
        # We extract features from multiple stages of each to build a cross-backbone feature pyramid.
        
        # Load EfficientNet B3
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # Load RegNet-Y-400MF
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_b = nn.Sequential(*list(self.backbone_b.children())[:-1]) # Remove head
        
        # We need to know the spatial dimensions and channel dims of the stages.
        # We will probe with a dummy input to get these.
        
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
                # Fallback to standard 224x224 if shape is ambiguous, but we expect 4D or 3D
                C, H, W = 3, 224, 224
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Extract features from specific stages of EfficientNet B3
            # EfficientNet B3 structure:
            # 0: Conv2d (Stem)
            # 1-4: MBConv (Stage 1)
            # 5-8: MBConv (Stage 2)
            # 9-15: MBConv (Stage 3)
            # 16-22: MBConv (Stage 4)
            # 23: Conv2d (Final projection)
            
            # We want to capture after the end of each stage.
            # Stage 1 ends at index 4
            # Stage 2 ends at index 8
            # Stage 3 ends at index 15
            # Stage 4 ends at index 22
            
            stage_features_a = []
            x = dummy
            target_indices_a = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_a:
                    stage_features_a.append(x)
            
            # Extract features from specific stages of RegNet-Y-400MF
            # RegNet-Y-400MF structure:
            # 0: Conv2d (Stem)
            # 1: Bottleneck (Stage 1)
            # 2: Bottleneck (Stage 2)
            # 3: Bottleneck (Stage 3)
            # 4: Bottleneck (Stage 4)
            # 5: Conv2d (Final projection)
            
            # We want to capture after the end of each stage.
            # Stage 1 ends at index 1
            # Stage 2 ends at index 2
            # Stage 3 ends at index 3
            # Stage 4 ends at index 4
            
            stage_features_b = []
            x = dummy
            target_indices_b = [1, 2, 3, 4]
            
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in target_indices_b:
                    stage_features_b.append(x)
            
            # Combine all stage features from both backbones
            all_stage_features = stage_features_a + stage_features_b
            
            # Safety check
            if not all_stage_features:
                all_stage_features = [x]
            
            # Get dimensions
            dims = [f.shape[1] for f in all_stage_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 256
            
            self.fusion_head = CrossBackbonePyramidFusion(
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
        
        # Extract multi-scale features from backbone A (EfficientNet B3)
        stage_features_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                stage_features_a.append(h)
        
        # Extract multi-scale features from backbone B (RegNet-Y-400MF)
        stage_features_b = []
        h = x
        target_indices_b = [1, 2, 3, 4]
        
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices_b:
                stage_features_b.append(h)
        
        # Combine all stage features
        all_stage_features = stage_features_a + stage_features_b
        
        # If no features were captured (should not happen), fallback to last
        if not all_stage_features:
            all_stage_features = [h]
            
        if is_probing:
            # Return a dummy tensor for probing if needed
            return adaptive_pool_flatten(all_stage_features[-1])
        
        # Fuse using Cross-Backbone Feature Pyramid
        return self.fusion_head(all_stage_features)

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