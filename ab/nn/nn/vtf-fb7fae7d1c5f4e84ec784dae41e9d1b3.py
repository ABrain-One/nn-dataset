import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision

# -------------------------------------------------
# Helper: Adaptive Pooling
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
from torch.amp import autocast, GradScaler

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Architecture: Multi-Scale Feature Pyramid with SE-Gating
# -------------------------------------------------
class MultiScalePyramidHead(nn.Module):
    """
    Takes a list of feature maps from different stages.
    1. Projects each to a common dimension with BN and GELU.
    2. Aligns spatial dimensions to the largest map (preserves detail from early stages).
    3. Applies a SE (Squeeze-Excitation) style gating mechanism over the concatenated spatial maps.
    4. Fuses via weighted sum (guided by SE).
    5. Pools and classifies with a deeper MLP head.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Conv2d(dim, out_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            ))
        
        # SE-Gating: Squeeze (GAP) -> Excite (FC) -> ReLU -> FC -> Sigmoid
        # This creates a channel-wise attention map that guides the fusion.
        self.se_squeeze = nn.AdaptiveAvgPool2d(1)
        self.se_fc1 = nn.Linear(out_dim * self.num_inputs, out_dim * self.num_inputs // 4, bias=False)
        self.se_fc2 = nn.Linear(out_dim * self.num_inputs // 4, out_dim * self.num_inputs, bias=False)
        
        # Classifier with a deeper MLP for better non-linear combination
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.Linear(out_dim, out_dim),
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
        # Target spatial size: the largest map (early stage)
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        projected_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = nn.functional.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
            proj = self.projectors[i](fm)
            projected_maps.append(proj)
        
        # Concatenate for SE gating
        # Shape: (B, num_inputs * out_dim, H, W)
        concat_maps = torch.cat(projected_maps, dim=1)
        
        # Squeeze
        se_input = self.se_squeeze(concat_maps).flatten(1) # (B, num_inputs * out_dim)
        
        # Excite
        se_out = F.relu(self.se_fc1(se_input))
        se_out = torch.sigmoid(self.se_fc2(se_out)) # (B, num_inputs * out_dim)
        
        # Reshape to apply to spatial maps
        se_weights = se_out.view(B, self.num_inputs, -1, 1, 1) # (B, num_inputs, out_dim, 1, 1)
        
        # Apply weights to each projected map
        weighted_maps = []
        for i in range(self.num_inputs):
            w = se_weights[:, i, :, :, :] # (B, out_dim, 1, 1)
            weighted_maps.append(projected_maps[i] * w)
        
        # Sum the weighted maps
        fused = torch.stack(weighted_maps, dim=0).sum(dim=0) # (B, out_dim, H, W)
        
        # Global Average Pooling
        pooled = nn.functional.adaptive_avg_pool2d(fused, (1, 1)).flatten(1) # (B, out_dim)
        
        return self.classifier(pooled)

# -------------------------------------------------
# Net (Multi-Scale Hierarchical Gated Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet B3 as the primary backbone.
        # We extract features from multiple stages to build a feature pyramid.
        
        # Load EfficientNet B3
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        # Remove head
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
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
            # EfficientNet B3 structure:
            # 0: Conv2d (Stem)
            # 1-4: MBConv (Stage 1)
            # 5-8: MBConv (Stage 2)
            # 9-15: MBConv (Stage 3)
            # 16-22: MBConv (Stage 4)
            # 23: Conv2d (Final projection)
            
            # We capture the output of each major stage.
            # Indices: 4 (End Stage 1), 8 (End Stage 2), 15 (End Stage 3), 22 (End Stage 4)
            
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                 stage_features = [x]
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Increased out_dim to 512 to provide more capacity in the fusion and head.
            out_dim = 512
            
            self.fusion_head = MultiScalePyramidHead(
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
        
        # Extract multi-scale features
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using Multi-Scale Pyramid Head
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