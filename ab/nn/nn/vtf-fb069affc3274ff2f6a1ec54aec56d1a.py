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
# New Architecture Components: Dual-Backbone Gated Multi-Scale Fusion
# -------------------------------------------------

class GatedMultiScaleFusion(nn.Module):
    """
    Fuses features from multiple backbones and multiple scales using a learnable gating mechanism.
    This allows the model to adaptively weigh the contribution of each feature stream (e.g., 
    EfficientNet vs RegNet, shallow vs deep) based on the input content.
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
        # and outputs a weight for each input stream
        self.gate = nn.Sequential(
            nn.Linear(out_dim * self.num_inputs, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, self.num_inputs),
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
        # We use EfficientNet B3 and RegNet Y 400MF as complementary backbones.
        # EfficientNet: Multi-scale features from stages 1, 2, 3, 4.
        # RegNet: Pooled features from the final stage.
        
        # Load EfficientNet B3 (remove head)
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_a = nn.Sequential(*list(self.backbone_a.children())[:-1])
        
        # Load RegNet Y 400MF (remove head)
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
            
            # --- Extract EfficientNet Multi-Scale Features ---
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
            
            # Pool each EfficientNet stage feature to 1D vector
            pooled_a = [adaptive_pool_flatten(f) for f in stage_features_a]
            dims_a = [f.shape[1] for f in pooled_a]
            
            # --- Extract RegNet Features ---
            x_b = dummy
            for layer in self.backbone_b:
                x_b = layer(x_b)
            
            # RegNet output is already 4D (B, C, H, W) or flattened? 
            # In torchvision, regnet_y_400mf output is (B, C) after head, but we removed head.
            # So x_b is (B, C, H, W). We pool it.
            pooled_b = [adaptive_pool_flatten(x_b)]
            dims_b = [pooled_b[0].shape[1]]
            
            # Combine all input dimensions for the fusion head
            all_dims = dims_a + dims_b
            all_pooled = pooled_a + pooled_b
            
            # Build Fusion Head
            # Common output dimension for the fusion
            out_dim = 512
            
            self.fusion_head = GatedMultiScaleFusion(
                input_dims=all_dims,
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
        
        # --- Extract EfficientNet Multi-Scale Features ---
        stage_features_a = []
        h = x
        target_indices_a = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_a):
            h = layer(h)
            if i in target_indices_a:
                stage_features_a.append(h)
        
        if not stage_features_a:
            stage_features_a = [h]
            
        pooled_a = [adaptive_pool_flatten(f) for f in stage_features_a]
        
        # --- Extract RegNet Features ---
        h_b = x
        for layer in self.backbone_b:
            h_b = layer(h_b)
        
        pooled_b = [adaptive_pool_flatten(h_b)]
        
        if is_probing:
            # Return a dummy tensor for probing if needed
            # We return the concatenated pooled features to allow dimension inference if needed externally,
            # but here we just return the last one to match the signature if used for probing.
            # However, the head is built in init, so probing is only for shape check.
            return adaptive_pool_flatten(stage_features_a[-1])
        
        # Combine all pooled features
        all_pooled = pooled_a + pooled_b
        
        # Fuse using Gated Multi-Scale Fusion
        return self.fusion_head(all_pooled)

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