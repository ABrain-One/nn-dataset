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
# New Architecture Components: Gated Multi-Scale Transformer Fusion
# -------------------------------------------------

class GatedFusionBlock(nn.Module):
    """
    A fusion block that takes two feature vectors (from different backbones or stages)
    and fuses them using a gating mechanism and a small transformer-style attention.
    """
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        # Projections for Query, Key, Value
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        
        # Gating mechanism: learns to weight the contribution of the second feature
        self.gate_proj = nn.Linear(dim, dim)
        
        # Output projection
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, x2):
        """
        x1, x2: (B, dim)
        Returns: (B, dim)
        """
        B = x1.shape[0]
        
        # Compute attention
        q = self.q_proj(x1).view(B, self.num_heads, self.head_dim)
        k = self.k_proj(x2).view(B, self.num_heads, self.head_dim)
        v = self.v_proj(x2).view(B, self.num_heads, self.head_dim)
        
        # Scaled Dot Product Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Context
        context = torch.matmul(attn_weights, v)
        context = context.view(B, -1)
        
        # Gating: Learn to blend x1 and the attended context
        gate = torch.sigmoid(self.gate_proj(x1))
        fused = gate * context + (1 - gate) * x1
        
        # Residual and Norm
        out = self.out_proj(fused)
        out = self.norm(x1 + self.dropout(out))
        
        return out

class MultiScaleTransformerHead(nn.Module):
    """
    Takes feature vectors from multiple stages/backbones, projects them to a common dimension,
    and fuses them using a sequence of GatedFusionBlocks.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        
        # Project each input to common dimension
        self.projectors = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, out_dim), nn.GELU(), nn.Dropout(dropout_prob))
            for dim in input_dims
        ])
        
        # Sequential Gated Fusion
        # We fuse the first two, then fuse the result with the third, etc.
        self.fusion_blocks = nn.ModuleList()
        for _ in range(self.num_inputs - 1):
            self.fusion_blocks.append(GatedFusionBlock(out_dim, num_heads=4, dropout=dropout_prob))
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_list):
        """
        feature_list: List of tensors, each (B, D_i)
        """
        # Project all to common dim
        projected = [self.projectors[i](feature_list[i]) for i in range(self.num_inputs)]
        
        # Sequential Fusion
        fused = projected[0]
        for i in range(1, self.num_inputs):
            fused = self.fusion_blocks[i-1](fused, projected[i])
        
        return self.classifier(fused)

# -------------------------------------------------
# Net (Multi-Scale Gated Transformer Architecture)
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
        # We extract features from multiple stages (stages 1, 2, 3, 4) to build a multi-scale representation.
        # This is fundamentally different from just taking the final pooled output.
        
        # Load EfficientNet B3
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        # We need to unwrap it to access stages.
        # EfficientNet B3 structure in torchvision:
        # self.features is a Sequential of layers.
        # We will manually extract features from specific indices.
        
        # Remove the head to get features
        # The head is usually the last layer (classifier)
        # We keep the features as a Sequential for easy iteration
        self.backbone_features = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # We need to know the channel dimensions and spatial sizes of the stages to build the head.
        # We will probe with a dummy input.
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Extract features from specific stages
            # EfficientNet B3 stages end at indices: 4, 8, 15, 22 (approx, depends on version)
            # Let's capture after the end of each stage.
            stage_features = []
            x = dummy
            target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_features):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            # If indices didn't match perfectly, fallback to last
            if not stage_features:
                stage_features = [x]
            
            # Pool each stage feature to get a vector
            pooled_features = [adaptive_pool_flatten(f) for f in stage_features]
            dims = [f.shape[1] for f in pooled_features]
            
            # Build Head
            out_dim = 256
            self.head = MultiScaleTransformerHead(dims, out_dim, num_classes, dropout_prob)
            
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
        
        for i, layer in enumerate(self.backbone_features):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        # Pool to vectors
        pooled_features = [adaptive_pool_flatten(f) for f in stage_features]
        
        if is_probing:
            return torch.cat(pooled_features, dim=1)
        
        # Fuse via Head
        return self.head(pooled_features)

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