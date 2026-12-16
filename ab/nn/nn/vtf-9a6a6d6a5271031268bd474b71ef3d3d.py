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
# New Architecture Components: Cross-Backbone Feature Pyramid
# -------------------------------------------------

class CrossBackbonePyramidFusion(nn.Module):
    """
    Fuses features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF) 
    across multiple stages.
    
    Strategy:
    1. Extract 4 stages from EfficientNet-B3 (indices 4, 8, 15, 22).
    2. Extract 4 stages from RegNet-Y-400MF (indices 1, 4, 7, 10).
    3. Align spatial dimensions of corresponding stages (e.g., Stage 1 of B3 with Stage 1 of RegNet).
    4. Project both to a common channel dimension (e.g., 128).
    5. Fuse via concatenation + 1x1 Conv + BatchNorm + GELU.
    6. Global Average Pooling.
    7. Classifier with Dropout.
    
    This leverages complementary features: EfficientNet is strong on texture/shape, 
    RegNet on structure/geometry.
    """
    def __init__(self, b3_dims, regnet_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_stages = len(b3_dims)
        self.b3_dims = b3_dims
        self.regnet_dims = regnet_dims
        
        # Common intermediate dimension for fusion
        self.fusion_dim = 128
        
        # Projectors for B3 stages
        self.b3_projectors = nn.ModuleList()
        for dim in b3_dims:
            self.b3_projectors.append(nn.Conv2d(dim, self.fusion_dim, kernel_size=1, bias=False))
            
        # Projectors for RegNet stages
        self.regnet_projectors = nn.ModuleList()
        for dim in regnet_dims:
            self.regnet_projectors.append(nn.Conv2d(dim, self.fusion_dim, kernel_size=1, bias=False))
            
        # Fusion layers: Concatenate projected B3 and RegNet features (2 * fusion_dim channels)
        # Then project down to out_dim
        self.fusion_conv = nn.Conv2d(self.fusion_dim * 2, out_dim, kernel_size=1, bias=False)
        self.fusion_norm = nn.BatchNorm2d(out_dim)
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, b3_features, regnet_features):
        """
        b3_features: List of tensors (B, C_i, H_i, W_i) from EfficientNet-B3
        regnet_features: List of tensors (B, C_j, H_j, W_j) from RegNet-Y-400MF
        """
        if len(b3_features) != len(regnet_features):
            raise ValueError("Number of stages must match")
            
        fused_maps = []
        
        for i in range(self.num_stages):
            fm_b3 = b3_features[i]
            fm_reg = regnet_features[i]
            
            # Align spatial dimensions to the larger of the two (usually B3 stage 1 is largest)
            # We resize the smaller one to match the larger one to preserve detail.
            h_b3, w_b3 = fm_b3.shape[2], fm_b3.shape[3]
            h_reg, w_reg = fm_reg.shape[2], fm_reg.shape[3]
            
            target_h = max(h_b3, h_reg)
            target_w = max(w_b3, w_reg)
            
            if fm_b3.shape[2] != target_h or fm_b3.shape[3] != target_w:
                fm_b3 = nn.functional.interpolate(fm_b3, size=(target_h, target_w), mode='bilinear', align_corners=False)
            if fm_reg.shape[2] != target_h or fm_reg.shape[3] != target_w:
                fm_reg = nn.functional.interpolate(fm_reg, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
            # Project
            proj_b3 = self.b3_projectors[i](fm_b3)
            proj_reg = self.regnet_projectors[i](fm_reg)
            
            # Concatenate
            cat = torch.cat([proj_b3, proj_reg], dim=1)
            
            # Fuse
            fused = self.fusion_conv(cat)
            fused = self.fusion_norm(fused)
            fused = nn.GELU()(fused)
            
            fused_maps.append(fused)
        
        # Stack and average the fused maps from all stages
        # This creates a multi-scale average representation
        stacked = torch.stack(fused_maps, dim=0) # (N, B, C, H, W)
        averaged = stacked.mean(dim=0) # (B, C, H, W)
        
        # Global Average Pooling
        pooled = self.pool(averaged).flatten(1) # (B, C)
        
        return self.classifier(pooled)

# -------------------------------------------------
# Net (Cross-Backbone Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # Backbone A: EfficientNet-B3
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])
        
        # Backbone B: RegNet-Y-400MF
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_b = nn.Sequential(*list(self.backbone_b.children())[:-1])
        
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
            
            # --- Extract EfficientNet-B3 Features ---
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            b3_features = []
            x = dummy
            b3_indices = [4, 8, 15, 22]
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in b3_indices:
                    b3_features.append(x)
            
            if not b3_features:
                b3_features = [x]
            
            # --- Extract RegNet-Y-400MF Features ---
            # RegNet structure:
            # 0: Stem (Conv)
            # 1-3: Stage 1 (3 blocks)
            # 4-6: Stage 2 (3 blocks)
            # 7-9: Stage 3 (3 blocks)
            # 10: Stage 4 (1 block)
            # Indices: 3 (End Stage 1), 6 (End Stage 2), 9 (End Stage 3), 10 (End Stage 4)
            regnet_features = []
            x = dummy
            regnet_indices = [3, 6, 9, 10]
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in regnet_indices:
                    regnet_features.append(x)
            
            if not regnet_features:
                regnet_features = [x]
            
            # Ensure we have 4 features for both. If not, pad or trim? 
            # RegNet-Y-400MF has 4 stages. EfficientNet-B3 has 4 stages.
            # If indices don't match exactly due to version differences, we might have fewer.
            # For robustness, we assume the standard structure.
            
            b3_dims = [f.shape[1] for f in b3_features]
            regnet_dims = [f.shape[1] for f in regnet_features]
            
            # If lengths don't match, we need to handle it. 
            # But for standard models, they should be 4.
            # If not, we truncate the longer one to the shorter one.
            min_len = min(len(b3_dims), len(regnet_dims))
            b3_dims = b3_dims[:min_len]
            regnet_dims = regnet_dims[:min_len]
            
            # Build Fusion Head
            out_dim = 512
            
            self.fusion_head = CrossBackbonePyramidFusion(
                b3_dims=b3_dims,
                regnet_dims=regnet_dims,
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
        
        # --- Extract EfficientNet-B3 Features ---
        b3_features = []
        h = x
        b3_indices = [4, 8, 15, 22]
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in b3_indices:
                b3_features.append(h)
        
        if not b3_features:
            b3_features = [h]
            
        # --- Extract RegNet-Y-400MF Features ---
        regnet_features = []
        h = x
        regnet_indices = [3, 6, 9, 10]
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in regnet_indices:
                regnet_features.append(h)
        
        if not regnet_features:
            regnet_features = [h]
            
        if is_probing:
            return adaptive_pool_flatten(b3_features[-1])
        
        # Fuse using Cross-Backbone Pyramid
        return self.fusion_head(b3_features, regnet_features)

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