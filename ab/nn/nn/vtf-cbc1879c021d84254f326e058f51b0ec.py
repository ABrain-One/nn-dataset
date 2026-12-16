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
# New Architecture Components: Multi-Backbone Multi-Scale Fusion
# -------------------------------------------------

class CrossBackboneFusion(nn.Module):
    """
    Fuses features from multiple backbones and multiple scales.
    1. Project each input to a common dimension.
    2. Apply learnable gating over the set of all inputs (flattened backbone x scale).
    3. Fuse via weighted sum.
    4. Classify.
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
        
        # Gating Network: Takes concatenation of projected features
        # Outputs a weight for each input
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, out_dim // 2),
            nn.GELU(),
            nn.Linear(out_dim // 2, self.num_inputs),
            nn.Softmax(dim=1)
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_prob),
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

# -------------------------------------------------
# Net (Multi-Backbone Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet B3 and RegNet Y 400MF as dual backbones.
        # We extract features from specific stages of each.
        
        # EfficientNet B3
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])
        
        # RegNet Y 400MF
        self.backbone_b = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        # RegNet structure: stem, then stages. 
        # We need to unwrap it to access stages.
        # RegNetY in torchvision has 'stem', 's1', 's2', 's3', 's4', 's5'
        # But wait, the TorchVision wrapper unwraps children.
        # Let's use the wrapper to be consistent and safe.
        # However, the wrapper removes the last layer (head).
        # For RegNet, the head is the classifier. The features are the stem + stages.
        # Let's just use the raw model and slice it, or use the wrapper.
        # Using the wrapper is safer for standard torchvision models.
        # But we need intermediate features.
        # The wrapper returns the output of the last kept layer.
        # So if we want intermediate features, we must iterate through the layers of the unwrapped model.
        
        # Let's create a helper to get intermediate features from an unwrapped sequential model.
        # We will keep the full feature extractor for both.
        
        # For EfficientNet, we already have self.backbone_a as Sequential.
        # For RegNet, let's do the same.
        # RegNetY children: [stem, s1, s2, s3, s4, s5, head]
        # We want to keep stem, s1, s2, s3, s4, s5.
        # So we remove the last child (head).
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
            
            # Extract features from EfficientNet B3
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            # Note: EfficientNet B3 has 24 layers in features (0-23).
            # 0: Stem
            # 1-4: Stage 1
            # 5-8: Stage 2
            # 9-15: Stage 3
            # 16-22: Stage 4
            # 23: Final Conv
            # We capture at 4, 8, 15, 22.
            
            feat_a = []
            x = dummy
            target_indices_a = [4, 8, 15, 22]
            for i, layer in enumerate(self.backbone_a):
                x = layer(x)
                if i in target_indices_a:
                    feat_a.append(x)
            
            # Extract features from RegNet Y 400MF
            # RegNetY structure:
            # 0: Stem
            # 1: Stage 1 (s1)
            # 2: Stage 2 (s2)
            # 3: Stage 3 (s3)
            # 4: Stage 4 (s4)
            # 5: Stage 5 (s5)
            # We capture at the end of each stage.
            # Since it's a Sequential of 6 modules (stem + 5 stages), we capture after each module.
            # Indices: 0, 1, 2, 3, 4, 5
            # However, Stem output is high res. Stage 1 is lower res.
            # Let's capture after Stage 1 (index 1), Stage 3 (index 3), and Stage 5 (index 5).
            # This gives us 3 scales from RegNet.
            
            feat_b = []
            x = dummy
            target_indices_b = [1, 3, 5]
            for i, layer in enumerate(self.backbone_b):
                x = layer(x)
                if i in target_indices_b:
                    feat_b.append(x)
            
            # Pool all features to 1D
            pooled_feats = []
            dims = []
            for f in feat_a + feat_b:
                pf = adaptive_pool_flatten(f)
                pooled_feats.append(pf)
                dims.append(pf.shape[1])
            
            # Build Fusion Head
            # Common output dimension
            out_dim = 512
            
            self.fusion_head = CrossBackboneFusion(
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
        
        # Extract features from EfficientNet B3
        feat_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                feat_a.append(h)
        
        # Extract features from RegNet Y 400MF
        feat_b = []
        h = x
        target_indices_b = [1, 3, 5]
        for i, layer in enumerate(self.backbone_b):
            h = layer(h)
            if i in target_indices_b:
                feat_b.append(h)
        
        if is_probing:
            return adaptive_pool_flatten(feat_a[-1])
        
        # Pool all features
        pooled_feats = [adaptive_pool_flatten(f) for f in feat_a + feat_b]
        
        # Fuse using Cross-Backbone Fusion
        return self.fusion_head(pooled_feats)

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