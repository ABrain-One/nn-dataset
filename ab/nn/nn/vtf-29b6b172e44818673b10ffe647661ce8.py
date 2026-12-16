import torch
import torch.nn as nn
import numpy as np
import gc
import math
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
# New Architectural Components
# -------------------------------------------------

class MultiScaleStageExtractor(nn.Module):
    """
    Extracts features from specific stages of a torchvision backbone.
    We assume the backbone's 'm' is an nn.Sequential.
    We will run the layers sequentially and capture outputs at specified indices.
    """
    def __init__(self, backbone, stage_indices, dropout_prob):
        super().__init__()
        self.backbone = backbone
        self.stage_indices = stage_indices
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, x):
        # x: (B, C, H, W)
        # Run backbone layers sequentially
        y = x
        captured = []
        
        # The backbone's 'm' is the Sequential of layers
        layers = self.backbone.m
        
        for i, layer in enumerate(layers):
            y = layer(y)
            # If this layer index is in our target stages, capture the output
            if i in self.stage_indices:
                # Ensure it's 4D. If it's 2D (flattened), we can't easily do spatial ops, 
                # but EfficientNet stages are 4D.
                if y.dim() == 4:
                    captured.append(y)
                else:
                    # If flattened, we might need to reshape? 
                    # Standard EfficientNet features are 4D until the very end.
                    # If we hit a flattened stage, skip or pool.
                    captured.append(torch.nn.functional.adaptive_avg_pool2d(y.unsqueeze(2).unsqueeze(3), (1,1)).squeeze(2).squeeze(3))
        
        return captured

class SpatialGatedFusion(nn.Module):
    """
    Fuses multi-scale features from two backbones using a gating mechanism.
    Input: List of feature maps (B, C, H, W) from backbone A
           List of feature maps (B, C, H, W) from backbone B
    Output: Fused global vector
    """
    def __init__(self, dims_a, dims_b, out_dim, dropout_prob):
        super().__init__()
        self.dims_a = dims_a
        self.dims_b = dims_b
        self.out_dim = out_dim
        
        # Project each stage to a common dimension (e.g., 256)
        self.projs_a = nn.ModuleList([nn.Conv2d(c, 256, kernel_size=1, bias=False) for c in dims_a])
        self.projs_b = nn.ModuleList([nn.Conv2d(c, 256, kernel_size=1, bias=False) for c in dims_b])
        
        # We will concatenate the pooled features from all stages of both backbones
        # Total features: len(dims_a) * 256 + len(dims_b) * 256
        
        total_dim = (len(dims_a) + len(dims_b)) * 256
        
        # Gating network: takes the concatenated features, produces weights for each stage?
        # Or simply a large MLP to fuse.
        # Let's use a simple MLP with dropout.
        self.fusion_mlp = nn.Sequential(
            nn.Linear(total_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim)
        )
        
    def forward(self, feats_a, feats_b):
        # feats_a: list of tensors
        # feats_b: list of tensors
        
        pooled_a = []
        for i, feat in enumerate(feats_a):
            if feat.dim() == 4:
                proj = self.projs_a[i](feat)
                pooled_a.append(torch.nn.functional.adaptive_avg_pool2d(proj, (1, 1)).flatten(1))
            else:
                # Should not happen if we handle in extractor, but just in case
                pooled_a.append(feat)
        
        pooled_b = []
        for i, feat in enumerate(feats_b):
            if feat.dim() == 4:
                proj = self.projs_b[i](feat)
                pooled_b.append(torch.nn.functional.adaptive_avg_pool2d(proj, (1, 1)).flatten(1))
            else:
                pooled_b.append(feat)
        
        # Concatenate all
        all_feats = pooled_a + pooled_b
        fused = torch.cat(all_feats, dim=1)
        
        return self.fusion_mlp(fused)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_Gated_Fusion"
        self.use_amp = prm.get("use_amp", False)
        self.dropout_prob = float(prm.get('dropout', 0.1)) # Store dropout prob

        # Backbone A: EfficientNet-V2-S
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # Backbone B: MobileNetV2 (Lightweight, different family)
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # We need to identify the stage indices and channel dimensions.
        # We will infer this dynamically in _init_params or a helper.
        
        self.extractor_a = MultiScaleStageExtractor(self.backbone_a, stage_indices=[], dropout_prob=self.dropout_prob)
        self.extractor_b = MultiScaleStageExtractor(self.backbone_b, stage_indices=[], dropout_prob=self.dropout_prob)
        
        # We will determine the number of stages and dims dynamically.
        # We assume we take the last 3 layers of the features module for each.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            H = in_shape[2] if len(in_shape)==4 else in_shape[1]
            W = in_shape[3] if len(in_shape)==4 else in_shape[2]
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Helper to get dims of last N layers
            def get_last_layer_dims(backbone, n_last=3):
                layers = backbone.m
                total_layers = len(layers)
                start_idx = total_layers - n_last
                indices = list(range(start_idx, total_layers))
                
                # Run forward to get dims
                x = dummy
                dims = []
                for i, layer in enumerate(layers):
                    x = layer(x)
                    if i in indices:
                        if x.dim() == 4:
                            dims.append(x.shape[1])
                        else:
                            dims.append(x.shape[1] if x.dim() == 2 else 0)
                return indices, dims
            
            indices_a, dims_a = get_last_layer_dims(self.backbone_a, 3)
            indices_b, dims_b = get_last_layer_dims(self.backbone_b, 3)
            
            # Update extractors
            self.extractor_a.stage_indices = indices_a
            self.extractor_b.stage_indices = indices_b
            
            # Create Fusion Module
            self.fusion = SpatialGatedFusion(dims_a, dims_b, out_dim=512, dropout_prob=self.dropout_prob).to(self.device)
            
            # Probe forward
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]
            
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout_prob),
            nn.Linear(dim_fused, num_classes)
        )
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Extract multi-scale features
        feats_a = self.extractor_a(x)
        feats_b = self.extractor_b(x)
        
        # Fuse
        fused = self.fusion(feats_a, feats_b)
        
        if is_probing: return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())
        
        backbone_ids = {id(p) for p in backbone_params}
        new_params = [p for p in new_params if id(p) not in backbone_ids]

        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': base_lr},
                {'params': new_params, 'lr': base_lr * 5.0}
            ],
            momentum=momentum,
            weight_decay=1e-4
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        self._scheduler = None
        self._global_step = 0

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        if self._scheduler is None:
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)
            
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                if current_step >= total_steps:
                    return 0.0
                progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                import math
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            
            self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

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
                
                self._scheduler.step()
                self._global_step += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 1