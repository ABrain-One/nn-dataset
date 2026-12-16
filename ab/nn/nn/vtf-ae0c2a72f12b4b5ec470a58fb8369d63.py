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
# New Architecture Components: Dual-Backbone Feature Pyramid with Gating
# -------------------------------------------------

class GatedDualPyramidFusion(nn.Module):
    """
    Fuses multi-scale features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF).
    
    1. Extracts features from specific stages of both backbones.
    2. Projects each feature map to a common dimension.
    3. Uses a learnable gating mechanism (softmax over the 8 feature streams) to weight their importance.
    4. Fuses the weighted features via a weighted sum.
    5. Applies a deep MLP head with BatchNorm and Dropout for classification.
    
    This approach leverages the complementary inductive biases of EfficientNet (MBConv) and RegNet (Bottleneck)
    while maintaining a parameter budget close to the model to improve.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
        
        # Learnable gating weights (softmax over the 8 stages)
        # Initialized to uniform (zeros) so it starts as an average
        self.gate = nn.Parameter(torch.zeros(self.num_inputs))
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier: Deeper head with BatchNorm to stabilize training with one epoch
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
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
            
        # Determine target spatial dimensions (use the smallest map's dimensions to avoid upscaling large maps unnecessarily? 
        # Actually, for CIFAR-10, upscaling small maps to the size of the largest map (Stage 1) is better for detail preservation.
        # However, Stage 1 is 32x32 (for 224 input) or 128x128 (for 256 input). 
        # Let's align to the largest spatial dimension available (Stage 1 of EfficientNet) to preserve detail.
        # We identify the largest map.
        max_h = max(fm.shape[2] for fm in feature_maps)
        max_w = max(fm.shape[3] for fm in feature_maps)
        
        projected = []
        for i, fm in enumerate(feature_maps):
            # Resize to common dimensions (largest)
            if fm.shape[2] != max_h or fm.shape[3] != max_w:
                fm = nn.functional.interpolate(fm, size=(max_h, max_w), mode='bilinear', align_corners=False)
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
# Net (Dual-Backbone Multi-Scale Gated Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet B3 and RegNet-Y-400MF.
        # RegNet-Y-400MF is small (~4M params), fitting within the budget while adding diversity.
        
        # Load EfficientNet B3
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # Load RegNet-Y-400MF
        # RegNet structure: stem + stages. 
        # We need to truncate the head. 
        # RegNetY has: stem, stage1, stage2, stage3, stage4, head
        # Truncating 1 removes the head.
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        # RegNetY is not a simple Sequential in the same way, but we can unwrap it.
        # Let's use the TorchVision wrapper for consistency and ease of truncation.
        # Actually, let's just instantiate and truncate manually if needed, or use the wrapper.
        # The wrapper handles the "get_model" vs "__dict__" logic.
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Note: TorchVision wrapper truncates 1 layer by default. 
        # For RegNetY, the last child is the head. So this removes the head.
        # We need to extract features from its stages.
        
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
            
            # --- Extract EfficientNet B3 Features ---
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            eff_features = []
            x = dummy
            target_indices_eff = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_eff:
                    eff_features.append(x)
            
            if not eff_features:
                eff_features = [x]
            
            # --- Extract RegNet-Y-400MF Features ---
            # RegNetY structure in torchvision:
            # self.stem, self.stage1, self.stage2, self.stage3, self.stage4, self.head
            # We truncated the head. So we have stem, stage1..4.
            # We want features from stage1, stage2, stage3, stage4.
            # Let's probe the children of self.backbone_b.m (the Sequential)
            
            reg_features = []
            x = dummy
            # RegNetY children: 0: stem, 1: stage1, 2: stage2, 3: stage3, 4: stage4
            # We capture after each stage.
            target_indices_reg = [1, 2, 3, 4]
            
            for i, layer in enumerate(self.backbone_b.m):
                x = layer(x)
                if i in target_indices_reg:
                    reg_features.append(x)
            
            if not reg_features:
                reg_features = [x]
            
            # Combine all features
            all_features = eff_features + reg_features
            dims = [f.shape[1] for f in all_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            # We have 8 inputs. 
            # out_dim = 256 seems reasonable.
            out_dim = 256
            
            self.fusion_head = GatedDualPyramidFusion(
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
        
        # --- Extract EfficientNet B3 Features ---
        eff_features = []
        h = x
        target_indices_eff = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_eff:
                eff_features.append(h)
        
        if not eff_features:
            eff_features = [h]
            
        # --- Extract RegNet-Y-400MF Features ---
        reg_features = []
        h = x
        target_indices_reg = [1, 2, 3, 4]
        
        for i, layer in enumerate(self.backbone_b.m):
            h = layer(h)
            if i in target_indices_reg:
                reg_features.append(h)
        
        if not reg_features:
            reg_features = [h]
            
        if is_probing:
            # Return a dummy tensor for probing if needed
            # Since we build the head in init, we just return the last feature flattened
            return adaptive_pool_flatten(reg_features[-1])
        
        # Combine all features
        all_features = eff_features + reg_features
        
        # Fuse using Gated Feature Pyramid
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