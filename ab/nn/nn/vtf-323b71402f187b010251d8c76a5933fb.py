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
# New Architecture Components: Gated Multi-Scale Fusion
# -------------------------------------------------

class GatedFeatureFusion(nn.Module):
    """
    Takes a list of feature maps (from different scales/stages), projects them to a common dimension,
    applies channel attention, and fuses them via learned gating (softmax over stages).
    This allows the network to dynamically decide which scale is most informative for each input.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        self.channel_attentions = nn.ModuleList()
        
        for dim in input_dims:
            # 1x1 conv to project channels
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            
            # Channel Attention (SE-like but lightweight)
            # We use a shared MLP across stages for the attention weights to keep params low
            self.channel_attentions.append(nn.Sequential(
                nn.Linear(out_dim, out_dim // 4),
                nn.GELU(),
                nn.Linear(out_dim // 4, out_dim),
                nn.Sigmoid()
            ))
        
        # Gating mechanism: learns a weight for each stage
        # Input: pooled features from all stages (B, num_stages, out_dim)
        # Output: weights (B, num_stages)
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, self.num_inputs),
            nn.Softmax(dim=1)
        )
        
        # Fusion: Weighted sum of attended, projected features
        # We also add a small MLP head for classification
        self.head = nn.Sequential(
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
        
        # Process each feature map
        processed_maps = []
        pooled_maps = []
        
        for i, fm in enumerate(feature_maps):
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Apply channel attention
            # Get global average pool for attention
            gap = proj.mean(dim=[2, 3]) # (B, out_dim)
            attn = self.channel_attentions[i](gap) # (B, out_dim)
            attn = attn.view(B, -1, 1, 1)
            attended = proj * attn
            
            # Pool for gating signal
            pooled = attended.mean(dim=[2, 3]) # (B, out_dim)
            pooled_maps.append(pooled)
            processed_maps.append(attended)
        
        # Create gating weights
        # Concatenate pooled features: (B, num_inputs * out_dim)
        gate_input = torch.cat(pooled_maps, dim=1)
        gate_weights = self.gate(gate_input) # (B, num_inputs)
        
        # Weighted sum of the pooled features
        # Reshape weights: (B, num_inputs, 1)
        gate_weights = gate_weights.unsqueeze(1)
        stacked_pooled = torch.stack(pooled_maps, dim=1) # (B, num_inputs, out_dim)
        fused_pooled = (stacked_pooled * gate_weights).sum(dim=1) # (B, out_dim)
        
        # Classification
        return self.head(fused_pooled)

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

        # --- Backbones ---
        # We use EfficientNet B3 as the primary backbone.
        # We will extract features from multiple stages (stages 1, 2, 3, 4) to build a feature pyramid.
        
        # Load EfficientNet B3
        # We need to access the internal stages. 
        # EfficientNet in torchvision has self.features which is a Sequential of blocks.
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1]) # Remove head
        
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
            # We will iterate through the backbone layers and capture outputs at specific indices.
            # EfficientNet B3 structure:
            # 0: Conv2d (Stem)
            # 1-4: MBConv (Stage 1)
            # 5-8: MBConv (Stage 2)
            # 9-15: MBConv (Stage 3)
            # 16-22: MBConv (Stage 4)
            # 23: Conv2d (Final projection)
            
            # We want to capture after the end of each stage.
            # Stage 1 ends at index 4 (layer 4 is the 4th MBConv block)
            # Stage 2 ends at index 8
            # Stage 3 ends at index 15
            # Stage 4 ends at index 22
            
            # However, indices can vary slightly or we might want the output of the final conv (23) for the deepest features.
            # Let's capture at indices 4, 8, 15, 22.
            
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            # Safety check: If for some reason the indices didn't match (e.g. different version), 
            # we might have fewer features. 
            # If we have less than 2, we can't really make a "pyramid" in the same way, 
            # but let's ensure we have at least the last one.
            if not stage_features:
                 # Fallback: just take the final output
                 stage_features = [x]
            
            # Get dimensions
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension for the pyramid
            # Increased out_dim to 512 to allow more capacity in the fusion head
            out_dim = 512
            
            self.fusion_head = GatedFeatureFusion(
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
        
        # If no features were captured (should not happen with standard EfficientNet), fallback to last
        if not stage_features:
            stage_features = [h]
            
        if is_probing:
            # Return a dummy tensor for probing if needed, 
            # but since we build the head in init, we just return the last feature flattened
            return adaptive_pool_flatten(stage_features[-1])
        
        # Fuse using Gated Feature Fusion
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