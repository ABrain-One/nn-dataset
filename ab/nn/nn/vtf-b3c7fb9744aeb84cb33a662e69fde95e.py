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
# New Architecture Components: Cross-Backbone Gated Fusion
# -------------------------------------------------

class CrossBackboneGatedFusion(nn.Module):
    """
    Fuses features from multiple backbones (EfficientNet B3 and RegNet-Y-400MF) 
    using a content-adaptive gating mechanism.
    
    1. Each backbone's multi-scale features are processed by a lightweight CNN stream 
       to extract discriminative spatial features.
    2. The outputs are projected to a common dimension.
    3. A gating network computes dynamic weights for each backbone's stream.
    4. The weighted sum is passed to a classifier.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature vector to a common dimension
        self.projectors = nn.ModuleList()
        for dim in input_dims:
            self.projectors.append(nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.GELU()
            ))
        
        # Gating Network: Takes the concatenation of projected features
        # and outputs a weight for each input
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, self.num_inputs),
            nn.Softmax(dim=1)
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_vectors):
        """
        feature_vectors: List of tensors, each (B, D_i)
        """
        projected = []
        for i, fv in enumerate(feature_vectors):
            projected.append(self.projectors[i](fv))
        
        # Concatenate all projected features for gating
        concat_proj = torch.cat(projected, dim=1)
        
        # Generate gates
        gates = self.gate(concat_proj) # (B, num_inputs)
        
        # Weighted sum
        # Reshape gates to (B, num_inputs, 1)
        gates = gates.unsqueeze(2)
        
        # Stack projected features to (B, num_inputs, out_dim)
        stacked = torch.stack(projected, dim=1)
        
        # Weighted sum
        fused = (stacked * gates).sum(dim=1) # (B, out_dim)
        
        return self.classifier(fused)

class BackboneStream(nn.Module):
    """
    Processes features from a single backbone's stages into a single vector.
    Uses a lightweight CNN to fuse multi-scale spatial features.
    """
    def __init__(self, stage_dims, out_dim, dropout_prob):
        super().__init__()
        self.num_stages = len(stage_dims)
        
        # Project each stage to a common intermediate dimension
        self.projectors = nn.ModuleList()
        for dim in stage_dims:
            self.projectors.append(nn.Conv2d(dim, 128, kernel_size=1, bias=False))
        
        # Fusion CNN: Takes the stacked, projected stages and fuses them
        # Input: (B, num_stages * 128, H, W)
        self.fusion_cnn = nn.Sequential(
            nn.Conv2d(self.num_stages * 128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )
        
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        H = feature_maps[0].shape[2]
        W = feature_maps[0].shape[3]
        
        projected = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = nn.functional.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            proj = self.projectors[i](fm)
            projected.append(proj)
        
        # Stack: (B, N * 128, H, W)
        stacked = torch.cat(projected, dim=1)
        
        # Fuse
        fused = self.fusion_cnn(stacked)
        
        # Pool
        pooled = self.pool(fused).flatten(1) # (B, out_dim)
        
        return pooled

# -------------------------------------------------
# Net (Multi-Backbone Multi-Scale Gated Fusion)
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
        # We extract features from multiple stages of each to build a feature pyramid.
        
        # Load EfficientNet B3
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1]) # Remove head
        
        # Load RegNet-Y-400MF
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_b = nn.Sequential(*list(self.backbone_b.children())[:-1]) # Remove head
        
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
            stage_features_a = []
            x = dummy
            target_indices_a = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_a:
                    stage_features_a.append(x)
            
            if not stage_features_a:
                stage_features_a = [x]
            
            # Extract features from specific stages of RegNet-Y-400MF
            # RegNet-Y-400MF structure (torchvision):
            # 0: Stem (Conv2d)
            # 1: Stage 1 (Sequential of BottleneckBlocks)
            # 2: Stage 2 (Sequential of BottleneckBlocks)
            # 3: Stage 3 (Sequential of BottleneckBlocks)
            # 4: Stage 4 (Sequential of BottleneckBlocks)
            
            # We capture the output of each stage.
            stage_features_b = []
            x = dummy
            # Indices 1, 2, 3, 4 correspond to the end of stages 1, 2, 3, 4
            target_indices_b = [1, 2, 3, 4]
            
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in target_indices_b:
                    stage_features_b.append(x)
            
            if not stage_features_b:
                stage_features_b = [x]
            
            # Build Streams
            out_dim_stream = 256
            
            self.stream_a = BackboneStream(
                stage_dims=[f.shape[1] for f in stage_features_a],
                out_dim=out_dim_stream,
                dropout_prob=dropout_prob
            )
            
            self.stream_b = BackboneStream(
                stage_dims=[f.shape[1] for f in stage_features_b],
                out_dim=out_dim_stream,
                dropout_prob=dropout_prob
            )
            
            # Build Fusion Head
            out_dim_fusion = 512
            
            self.fusion_head = CrossBackboneGatedFusion(
                input_dims=[out_dim_stream, out_dim_stream],
                out_dim=out_dim_fusion,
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
        
        # Extract multi-scale features from Backbone A
        stage_features_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                stage_features_a.append(h)
        
        if not stage_features_a:
            stage_features_a = [h]
            
        # Extract multi-scale features from Backbone B
        stage_features_b = []
        h = x
        target_indices_b = [1, 2, 3, 4]
        
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices_b:
                stage_features_b.append(h)
        
        if not stage_features_b:
            stage_features_b = [h]
            
        if is_probing:
            # Return a dummy tensor for probing if needed
            return torch.zeros(1, 1).to(self.device)
        
        # Process streams
        feat_a = self.stream_a(stage_features_a)
        feat_b = self.stream_b(stage_features_b)
        
        # Fuse using Cross-Backbone Gated Fusion
        return self.fusion_head([feat_a, feat_b])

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