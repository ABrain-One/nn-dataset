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
# Multi-Scale Feature Extraction Helper
# -------------------------------------------------
def extract_features(model, x, truncate=1):
    """
    Extracts intermediate features from a torchvision model.
    Returns a list of feature maps (B, C, H, W).
    """
    if not hasattr(model, 'm'):
        return [model(x)]
        
    m = model.m
    if not isinstance(m, nn.Sequential):
        # If not sequential, just run the whole thing
        return [model(x)]
        
    feats = []
    # We want to capture features from the end of the backbone.
    # For EfficientNet/RegNet/MobileNet, the 'm' is a Sequential of layers.
    # We iterate through the layers and collect outputs.
    # To keep it simple and robust, we collect the last 'truncate' layers' outputs?
    # Actually, let's collect the output of the last few blocks.
    
    # Strategy: Run through the sequential layers.
    # If the layer is a block that reduces spatial dimensions significantly, it's a stage.
    # Let's just take the output of the last 3 layers of the sequential backbone.
    # This corresponds roughly to stages 3, 4, 5 for most backbones.
    
    current = x
    # We need to handle the adapter if present in the wrapper, but 'm' is the backbone.
    # The wrapper's forward applies adapter then m.
    # Here we apply adapter manually if needed? 
    # The wrapper's 'm' expects 3 channels. If input is 3, adapter is Identity.
    # Let's assume input is 3 channels for the backbone.
    
    # We will collect the outputs of the last 3 modules in the sequential backbone.
    layers = list(m.children())
    # Filter out any non-tensor outputs? Most are tensors.
    
    # To be safe, we run the whole model but hook the last few layers.
    # Simpler approach: Just run the model and take the final output? 
    # No, the prompt asks for "features taken from several stages".
    
    # Let's modify the wrapper usage: 
    # We will manually iterate the 'm' layers.
    
    # Note: 'model' is the TorchVision wrapper. 'model.adapter' exists.
    # 'model.m' is the backbone sequential.
    
    if hasattr(model, 'adapter'):
        current = model.adapter(current)
    else:
        current = model.adapter(current) if hasattr(model, 'adapter') else current
        
    # Iterate through m
    # We want the outputs of the last 3 layers.
    # Let's assume the last 3 layers in the sequential are the final stages.
    # For EfficientNet: [features...], for RegNet: [stem, stages...], for MobileNet: [features]
    # Truncating 1 usually removes the classifier.
    # So m has all feature extraction layers.
    
    # Let's take the output of the last 3 layers of m.
    # If m has fewer than 3 layers, take all.
    num_to_take = min(3, len(layers))
    start_idx = len(layers) - num_to_take
    
    current = x
    if hasattr(model, 'adapter'):
        current = model.adapter(current)
        
    for i, layer in enumerate(layers):
        current = layer(current)
        if i >= start_idx:
            feats.append(current)
            
    return feats

# -------------------------------------------------
# Feature Pyramid Fusion with Attention
# -------------------------------------------------
class PyramidAttentionFusion(nn.Module):
    """
    Takes a list of feature maps (B, C, H, W) from different scales.
    Projects them to a common channel dimension, aligns spatial dimensions (upsample/pool to target),
    concatenates them, and applies a lightweight attention mechanism (SE or CBAM-like) 
    before global pooling and classification.
    """
    def __init__(self, input_channels_list, target_spatial, num_classes, dropout=0.2):
        super().__init__()
        self.num_scales = len(input_channels_list)
        self.target_spatial = target_spatial
        
        # Project each scale to a common channel dimension (e.g., 256)
        common_channels = 256
        
        # Projectors for each scale
        self.projectors = nn.ModuleList()
        for c_in in input_channels_list:
            self.projectors.append(nn.Sequential(
                nn.Conv2d(c_in, common_channels, kernel_size=1),
                nn.BatchNorm2d(common_channels),
                nn.GELU()
            ))
            
        # Spatial alignment: We will interpolate all to target_spatial
        # This is done in forward, no parameters needed.
        
        # After concatenation, we have (B, num_scales * common_channels, H, W)
        # Apply Channel Attention (SE Block)
        total_channels = self.num_scales * common_channels
        reduction = 16
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(total_channels, total_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(total_channels // reduction, total_channels),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(total_channels, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, features_list):
        """
        features_list: List of tensors (B, C_i, H_i, W_i)
        """
        B = features_list[0].shape[0]
        
        # Project and Align
        aligned_features = []
        for i, feat in enumerate(features_list):
            # Project
            proj = self.projectors[i](feat)
            # Align spatial dimensions to target_spatial
            if proj.shape[-2:] != self.target_spatial:
                proj = nn.functional.interpolate(proj, size=self.target_spatial, mode='bilinear', align_corners=False)
            aligned_features.append(proj)
            
        # Concatenate along channel dimension
        # (B, num_scales * common_channels, H, W)
        fused = torch.cat(aligned_features, dim=1)
        
        # Apply Channel Attention
        # (B, C, H, W) -> (B, C)
        attn_weights = self.attention(fused)
        # Reshape to (B, C, 1, 1)
        attn_weights = attn_weights.unsqueeze(-1).unsqueeze(-1)
        
        # Apply attention
        fused = fused * attn_weights
        
        # Global Average Pooling
        pooled = nn.functional.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        pooled = self.dropout(pooled)
        
        return self.classifier(pooled)

# -------------------------------------------------
# Net (Multi-Scale Pyramid Attention Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))
        num_classes = out_shape[0]
        
        # --- Backbones ---
        # 1. EfficientNet B3 (Strong semantic, heavy)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # 2. RegNet Y 400MF (Different family, efficient)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # 3. MobileNetV2 (Lightweight, different receptive fields)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # We will extract the last 3 feature maps from each backbone.
        # Total feature maps: 3 backbones * 3 scales = 9 feature maps.
        
        # Infer dimensions dynamically
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            H = in_shape[2] if len(in_shape)==4 else in_shape[1]
            W = in_shape[3] if len(in_shape)==4 else in_shape[2]
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Extract features from each backbone
            feats_a = extract_features(self.backbone_a, dummy)
            feats_b = extract_features(self.backbone_b, dummy)
            feats_c = extract_features(self.backbone_c, dummy)
            
            # Collect all feature maps
            all_feats = feats_a + feats_b + feats_c
            
            # Get channel dimensions
            input_channels_list = [f.shape[1] for f in all_feats]
            
            # Determine target spatial size. 
            # Let's use the size of the smallest feature map to avoid upscaling too much? 
            # Or a fixed small size like 7x7 or 14x14.
            # Let's use 7x7 for efficiency and strong global context.
            target_spatial = (7, 7)
            
            # Build Fusion Head
            self.fusion_head = PyramidAttentionFusion(
                input_channels_list=input_channels_list,
                target_spatial=target_spatial,
                num_classes=num_classes,
                dropout=dropout_prob
            )
            
            # Initialize new parameters
            for m in self.fusion_head.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                        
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
        feats_a = extract_features(self.backbone_a, x)
        feats_b = extract_features(self.backbone_b, x)
        feats_c = extract_features(self.backbone_c, x)
        
        all_feats = feats_a + feats_b + feats_c
        
        if is_probing:
            # Return a dummy tensor for probing if needed, 
            # but since we built the head in init, we don't strictly need probing in forward
            # for the classifier. However, to be safe:
            return all_feats[0].flatten(1)
            
        # Fuse via Pyramid Attention
        return self.fusion_head(all_feats)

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