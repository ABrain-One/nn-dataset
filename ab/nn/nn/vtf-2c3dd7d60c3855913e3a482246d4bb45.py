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

class MultiScaleFeatureExtractor(nn.Module):
    """
    Extracts features from multiple stages of a torchvision backbone.
    We identify stages by looking for the output of the 'features' module in standard models
    or by splitting the sequential layers. 
    For simplicity and robustness across different torchvision models (EfficientNet, RegNet, etc.),
    we will run the full backbone and capture the final feature map, 
    BUT we also want multi-scale. 
    Since we can't easily hook into arbitrary torchvision models without knowing their internal structure 
    (e.g. EfficientNet vs RegNet vs ResNet have different layer counts), 
    we will use a strategy: 
    1. Run the backbone to get the final feature map (deep semantics).
    2. Run a separate, smaller backbone or a subset of layers? 
    Actually, a robust way to get multi-scale features from a single torchvision model is to 
    use the model's 'features' attribute if available, or just take the final output and 
    rely on the fact that the final output of a CNN backbone is a spatial map (before pooling).
    
    However, the prompt asks for "features taken from several stages". 
    To do this generically:
    We will iterate through the backbone layers. If the backbone is a Sequential, we can capture 
    outputs at specific depths. 
    But different models have different depths.
    
    Alternative: Use TWO backbones of different scales? 
    No, the prompt suggests "features taken from several stages of the backbones".
    
    Let's implement a generic `MultiScaleExtractor` that takes a backbone module (Sequential) 
    and a list of relative depths (e.g., 0.25, 0.5, 0.75, 1.0) and captures the feature maps 
    at those points in the forward pass.
    """
    def __init__(self, backbone, capture_ratios=[0.25, 0.5, 0.75, 1.0]):
        super().__init__()
        self.backbone = backbone
        self.capture_ratios = capture_ratios
        self.num_layers = len(list(backbone.children()))
        self.capture_indices = [int(r * (self.num_layers - 1)) for r in capture_ratios]
        # Ensure unique indices, sorted
        self.capture_indices = sorted(list(set(self.capture_indices)))

    def forward(self, x):
        features = []
        h = x
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in self.capture_indices:
                features.append(h)
        # Ensure we always have at least the final output
        if not features:
            features.append(h)
        return features

class SpatialGatingFusion(nn.Module):
    """
    Fuses multi-scale features using spatial gating.
    1. Align all feature maps to the same spatial size (the smallest one, or a target size).
    2. Project to a common channel dimension.
    3. Compute a gating vector from the deepest feature (global context).
    4. Use the gating vector to weight the contributions of each scale.
    5. Fuse via weighted sum or concatenation.
    
    Here we use:
    - Project each scale to C_out.
    - Compute a global context vector from the deepest scale (via GAP).
    - Generate spatial attention maps for each scale using the context? 
      Or simpler: Use the context to generate a scalar weight for each scale (channel-wise gating).
    - Let's do: 
      Context = GAP(deepest_feat)
      Weights = Softmax(Linear(Context))  # Shape (B, num_scales)
      Fused = Sum( w_i * Proj_i(Feat_i) )  # All aligned to same spatial size.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_scales = len(input_dims)
        
        # Projectors for each scale
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
        
        # Gating Network: Takes global context from deepest feature
        # Deepest feature is the last in the list
        self.context_proj = nn.Linear(input_dims[-1], out_dim)
        
        # Generate weights for each scale
        self.gate = nn.Linear(out_dim, self.num_scales)
        
        # Final Classifier
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors (B, C_i, H_i, W_i), ordered from shallow to deep.
        """
        if not feature_maps:
            raise ValueError("No features")
        
        # Target spatial size: Use the size of the deepest feature (smallest spatial dims)
        # This forces upsampling of shallow features to match deep semantics.
        target_h, target_w = feature_maps[-1].shape[2], feature_maps[-1].shape[3]
        
        projected_maps = []
        for i, fm in enumerate(feature_maps):
            # Upsample to target size
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            proj = self.projectors[i](fm)
            projected_maps.append(proj)
        
        # Compute Context from deepest feature
        deepest = feature_maps[-1]
        if deepest.shape[2] != target_h or deepest.shape[3] != target_w:
            deepest = nn.functional.interpolate(deepest, size=(target_h, target_w), mode='bilinear', align_corners=False)
        context = self.pool(deepest).flatten(1) # (B, C_deepest)
        context = self.context_proj(context) # (B, out_dim)
        
        # Generate Gating Weights
        weights = self.gate(context) # (B, num_scales)
        weights = torch.softmax(weights, dim=1) # (B, num_scales)
        
        # Fuse
        # Stack projected maps: (B, num_scales, C, H, W)
        stacked = torch.stack(projected_maps, dim=1)
        
        # Apply weights: (B, num_scales, 1, 1, 1)
        w = weights.view(-1, self.num_scales, 1, 1, 1)
        fused = (stacked * w).sum(dim=1) # (B, C, H, W)
        
        # Pool and Classify
        pooled = self.pool(fused).flatten(1)
        return self.classifier(pooled)

# -------------------------------------------------
# Net (Multi-Scale Gated Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbone ---
        # We use EfficientNet B3 as the primary backbone.
        # We need to unwrap it to get the 'features' sequential module to iterate over layers.
        # TorchVision wrapper unwraps to a Sequential of layers.
        self.backbone = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # We need to know the dimensions of the features at the capture points.
        # We will probe this dynamically.
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # We need to extract features from the backbone at specific points.
            # Let's define capture ratios: 0.25, 0.5, 0.75, 1.0
            # We will manually run the backbone layers to get these features.
            
            # The backbone is a Sequential.
            layers = list(self.backbone.m.children())
            num_layers = len(layers)
            capture_ratios = [0.25, 0.5, 0.75, 1.0]
            capture_indices = [int(r * (num_layers - 1)) for r in capture_ratios]
            capture_indices = sorted(list(set(capture_indices)))
            
            features = []
            dims = []
            h = dummy
            for i, layer in enumerate(layers):
                h = layer(h)
                if i in capture_indices:
                    features.append(h)
                    dims.append(h.shape[1])
            
            # If we didn't capture enough (e.g. model structure changed), fallback to just the last one
            if len(features) < 2:
                features = [h]
                dims = [h.shape[1]]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            out_dim = 256
            
            self.fusion_head = SpatialGatingFusion(
                input_dims=dims,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
            )
            
            # Store capture indices for forward pass
            self.capture_indices = capture_indices
            self.num_layers = num_layers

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
        layers = list(self.backbone.m.children())
        features = []
        h = x
        for i, layer in enumerate(layers):
            h = layer(h)
            if i in self.capture_indices:
                features.append(h)
        
        if not features:
            features = [h]
            
        if is_probing:
            # Return a dummy tensor for probing if needed, 
            # but since we build the head in init, we just return the last feature flattened
            return adaptive_pool_flatten(features[-1])
        
        # Fuse using Spatial Gating
        return self.fusion_head(features)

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