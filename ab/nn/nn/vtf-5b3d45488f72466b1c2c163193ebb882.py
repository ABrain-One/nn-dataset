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
# New Architecture Components: Gated Feature Pyramid with Squeeze-and-Excitation
# -------------------------------------------------

class GatedSEFusion(nn.Module):
    """
    Fuses multi-scale features using:
    1. 1x1 Projections to align channels.
    2. Squeeze-and-Excitation (SE) blocks to recalibrate channel importance.
    3. Learnable Gating (Softmax over stages) to weight the contribution of each scale.
    4. Global Average Pooling.
    5. A robust MLP head with BatchNorm and Dropout.
    
    This addresses the limitations of simple averaging by allowing the network to
    dynamically suppress noisy scales (like early high-frequency features) and
    emphasize semantic scales, while SE blocks refine the feature representations
    before fusion.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # 1. Projectors: Align channel dimensions
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
        
        # 2. SE Blocks: Recalibrate channels for each projected feature
        self.se_blocks = nn.ModuleList()
        for _ in range(self.num_inputs):
            reduction = max(8, out_dim // 16)
            self.se_blocks.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(out_dim, reduction),
                nn.GELU(),
                nn.Linear(reduction, out_dim),
                nn.Sigmoid(),
                nn.Unflatten(1, (out_dim, 1, 1))
            ))
        
        # 3. Gating: Learnable weights for each stage
        # Initialize to uniform (zeros in logit space)
        self.gate_logits = nn.Parameter(torch.zeros(self.num_inputs))
        
        # 4. Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # 5. Classifier Head
        # Input: out_dim (from fused features)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        # Use the smallest spatial dimension as the target for alignment
        # Typically the deepest feature (last in list) is smallest
        H = feature_maps[-1].shape[2]
        W = feature_maps[-1].shape[3]
        
        processed_maps = []
        for i, fm in enumerate(feature_maps):
            # Align spatial dimensions to the smallest (deepest) scale
            # This forces the network to upsample fine details to match the semantic grid,
            # or we could downsample semantics to match fine details.
            # Upsampling semantics is often better for classification as it preserves
            # the semantic "center" of the object. However, for CIFAR-10, objects are
            # small. Let's align to the *first* (high-res) map to preserve detail?
            # Actually, standard FPN upsamples coarse to fine.
            # Let's align to the *largest* spatial dimension (first map) to preserve
            # high-frequency details which are crucial for CIFAR-10 textures.
            target_h = feature_maps[0].shape[2]
            target_w = feature_maps[0].shape[3]
            
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
            proj = self.projectors[i](fm)
            
            # Apply SE
            se_weight = self.se_blocks[i](proj)
            proj = proj * se_weight
            
            processed_maps.append(proj)
        
        # Stack: (N, B, C, H, W)
        stacked = torch.stack(processed_maps, dim=0)
        
        # Compute Gating Weights
        weights = torch.softmax(self.gate_logits, dim=0) # (N,)
        
        # Weighted Sum
        fused = torch.einsum('n,nbchw->bchw', weights, stacked)
        
        # Pool
        pooled = self.pool(fused).flatten(1) # (B, C)
        
        return self.head(pooled)

# -------------------------------------------------
# Net (Multi-Scale Gated SE Feature Pyramid Architecture)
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
        # We extract features from stages 1, 2, 3, 4.
        
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1]) # Remove head
        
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
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            # Get dimensions
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Increase out_dim to 512 to allow for richer representation in the head
            out_dim = 512
            
            self.fusion_head = GatedSEFusion(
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
        
        # Fuse using Gated SE Feature Pyramid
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