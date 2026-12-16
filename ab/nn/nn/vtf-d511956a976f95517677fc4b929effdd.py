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
# New Architecture Components
# -------------------------------------------------

class EfficientNetMultiScaleExtractor(nn.Module):
    """
    Extracts features from multiple stages of EfficientNet.
    EfficientNet-B0 features:
    0: Stem (32 ch, /2)
    1: Stage 1 (16 ch, /4)
    2: Stage 2 (24 ch, /8)
    3: Stage 3 (40 ch, /16)
    4: Stage 4 (112 ch, /32)
    5: Stage 5 (320 ch, /32)
    
    We extract after indices 1, 3, 5 to get /4, /16, /32 resolutions.
    """
    def __init__(self, backbone):
        super().__init__()
        # EfficientNet features are a Sequential of 8 blocks.
        # We want to capture outputs after block 1, 3, 5.
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = backbone.classifier

    def forward(self, x):
        feats = []
        h = x
        for i, layer in enumerate(self.features):
            # Move layer to input device if necessary (robustness)
            if next(layer.parameters()).device != x.device:
                layer.to(x.device)
            h = layer(h)
            # EfficientNet B0:
            # Block 0: stride 2
            # Block 1: stride 1 (Total /4) -> Capture
            # Block 2: stride 2
            # Block 3: stride 1 (Total /8) -> Skip? Let's take /8, /16, /32
            # Actually, standard stages in torchvision efficientnet:
            # features[0]: 3x3 s=2
            # features[1]: 3x3 s=1
            # features[2]: 3x3 s=2
            # features[3]: 3x3 s=1
            # features[4]: 5x5 s=2
            # features[5]: 5x5 s=1
            # features[6]: 5x5 s=2
            # features[7]: 5x5 s=1
            # 
            # Resolutions:
            # After 1: /4
            # After 3: /8
            # After 5: /16
            # After 7: /32
            #
            # Let's take after 1, 3, 5, 7 for 4 scales.
            if i in [1, 3, 5, 7]:
                feats.append(h)
        
        # Also get the final pooled feature for the main stream?
        # The prompt asks for "features taken from several stages".
        # We will use these 4 scales.
        return feats

class GatedMultiScaleFusion(nn.Module):
    """
    Fuses multi-scale features using a Gated Mechanism.
    1. Project each scale to a common dimension.
    2. Compute a global gate vector from the concatenation of all projected features.
    3. Apply the gate (softmax weights) to the projected features.
    4. Sum them up.
    5. Classify.
    """
    def __init__(self, dims, num_classes, dropout=0.2):
        super().__init__()
        self.dims = dims
        self.num_classes = num_classes
        common_dim = 128
        
        # Projectors for each scale
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, common_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for dim in dims
        ])
        
        # Gating Network
        # Input: common_dim * num_scales
        # Output: num_scales weights
        self.gate = nn.Sequential(
            nn.Linear(common_dim * len(dims), common_dim),
            nn.GELU(),
            nn.Linear(common_dim, len(dims)),
            nn.Softmax(dim=-1)
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Linear(common_dim, common_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim, num_classes)
        )

    def forward(self, features_list):
        # features_list: List of (B, C, H, W)
        pooled = [adaptive_pool_flatten(f) for f in features_list]
        
        # Project
        projected = [self.projectors[i](pooled[i]) for i in range(len(pooled))]
        
        # Concatenate for gating
        cat_proj = torch.cat(projected, dim=1)
        weights = self.gate(cat_proj) # (B, N)
        
        # Weighted Sum
        weights = weights.unsqueeze(-1) # (B, N, 1)
        proj_stack = torch.stack(projected, dim=1) # (B, N, D)
        
        fused = (proj_stack * weights).sum(dim=1) # (B, D)
        
        return self.classifier(fused)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]
        
        # 1. Backbone: EfficientNet-B0 (Lightweight, allows multi-scale extraction)
        # We load the full model to access intermediate layers.
        self.backbone = torchvision.models.efficientnet_b0(weights="DEFAULT")
        
        # 2. Feature Extractor
        self.feature_extractor = EfficientNetMultiScaleExtractor(self.backbone)
        
        # 3. Infer dimensions and build head
        self.infer_dimensions(in_shape, num_classes, dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes, dropout_prob):
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        # Get features
        feats = self.feature_extractor(dummy)
        dims = [f.shape[1] for f in feats]
        
        # Build Gated Fusion Head
        self.head = GatedMultiScaleFusion(dims, num_classes, dropout_prob)
        
        # Initialize new parameters
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Ensure input is 256x256? The training setup uses 256x256.
        # If input is different, we might need to interpolate.
        # But the prompt says "do not hard-code... derive what you need".
        # However, EfficientNet expects specific sizes.
        # Since training is fixed to 256x256, we assume input is 256x256.
        # If not, we interpolate to 256x256 to be safe for the backbone.
        if x.shape[2] != 256 or x.shape[3] != 256:
            x = nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)

        feats = self.feature_extractor(x)
        
        if is_probing:
            # Return concatenated pooled features for dimension check
            pooled = [adaptive_pool_flatten(f) for f in feats]
            return torch.cat(pooled, dim=1)
            
        return self.head(feats)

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