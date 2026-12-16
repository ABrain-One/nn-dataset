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
# New Architecture Components: Cross-Backbone Gated Multi-Scale Fusion
# -------------------------------------------------

class CrossBackboneGatedFusion(nn.Module):
    """
    Fuses multi-scale features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF).
    1. Extracts features from multiple stages of each backbone.
    2. Projects each stage to a common dimension using 1x1 convs.
    3. Normalizes with BatchNorm to align scales.
    4. Resizes to a common spatial resolution (the smallest, deepest scale).
    5. Applies learnable gating (softmax over all stages from both backbones) to weight each feature map.
    6. Fuses via weighted sum, pools, and classifies with a deep MLP head.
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
            
        # Determine target spatial dimensions (smallest scale, i.e., the last feature map)
        H = feature_maps[-1].shape[2]
        W = feature_maps[-1].shape[3]
        
        fused_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = nn.functional.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Normalize
            normed = self.norms[i](proj)
            
            fused_maps.append(normed)
        
        # Stack: (N, B, C, H, W)
        stacked = torch.stack(fused_maps, dim=0)
        
        # Compute Gating Weights
        weights = torch.softmax(self.gate, dim=0) # (N,)
        
        # Weighted Sum
        fused = (weights[:, None, None, None, None] * stacked).sum(dim=0) # (B, C, H, W)
        
        # Global Average Pooling
        pooled = self.pool(fused).flatten(1) # (B, C)
        
        return self.head(pooled)

# -------------------------------------------------
# Net (Multi-Backbone Multi-Scale Gated Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet-B3 and RegNet-Y-400MF as dual backbones.
        # We extract features from multiple stages of each to build a rich feature pyramid.
        
        # Load EfficientNet B3
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # Load RegNet-Y-400MF
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        # RegNet structure: stem, stages (list of blocks), head
        # We need to unwrap it to access stages easily or just take the output of the whole thing?
        # The TorchVision wrapper in the original model truncated the head.
        # Let's use the TorchVision wrapper for consistency and ease of access, or just standard torchvision.
        # To be safe and consistent with the "multi-stage" idea, let's manually extract from RegNet.
        # RegNet-Y-400MF has 4 stages.
        # We will use the TorchVision wrapper to get the features before the head.
        self.backbone_b_wrapper = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # However, the TorchVision wrapper returns the output of the last layer before the head.
        # For RegNet, that is the output of the last stage (Stage 4).
        # We want multiple stages.
        # Let's manually extract from the raw torchvision model for both to ensure we get the intermediate features.
        
        # Re-initialize backbone_b to be the raw model for feature extraction
        self.backbone_b_raw = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_b_raw = nn.Sequential(*list(self.backbone_b_raw.children())[:-1]) # Remove head
        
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
            
            # Extract features from EfficientNet B3
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            stage_features_a = []
            x = dummy
            target_indices_a = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_a:
                    stage_features_a.append(x)
            
            if not stage_features_a:
                stage_features_a = [x]
            
            # Extract features from RegNet-Y-400MF
            # RegNet structure: 
            # 0: Stem
            # 1: Stage 1
            # 2: Stage 2
            # 3: Stage 3
            # 4: Stage 4
            # (Depending on implementation, it might be a list of blocks)
            # Let's iterate and capture the output of each "stage" module if possible, or just take the final output if structure is complex.
            # For RegNet in torchvision, `self.m` is a Sequential of:
            # 0: Conv2d (Stem)
            # 1: Sequential (Stage 1)
            # 2: Sequential (Stage 2)
            # 3: Sequential (Stage 3)
            # 4: Sequential (Stage 4)
            # So indices 1, 2, 3, 4 correspond to the end of each stage.
            
            stage_features_b = []
            x = dummy
            target_indices_b = [1, 2, 3, 4]
            
            for i, layer in enumerate(self.backbone_b_raw):
                x = layer(x)
                if i in target_indices_b:
                    stage_features_b.append(x)
            
            if not stage_features_b:
                stage_features_b = [x]
            
            # Combine all features
            all_features = stage_features_a + stage_features_b
            dims = [f.shape[1] for f in all_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 256
            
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
        
        if not stage_features_a:
            stage_features_a = [h]
            
        # Extract multi-scale features from Backbone B (RegNet-Y-400MF)
        stage_features_b = []
        h = x
        target_indices_b = [1, 2, 3, 4]
        
        for i, layer in enumerate(self.backbone_b_raw):
            h = layer(h)
            if i in target_indices_b:
                stage_features_b.append(h)
        
        if not stage_features_b:
            stage_features_b = [h]
            
        if is_probing:
            return adaptive_pool_flatten(stage_features_a[-1])
        
        # Combine all features
        all_features = stage_features_a + stage_features_b
        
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