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
    Fuses features from two different backbones (EfficientNet-B3 and RegNet-Y-400MF).
    1. Extracts multi-scale features from EfficientNet (stages 1-4).
    2. Extracts multi-scale features from RegNet (stages 1-4).
    3. Projects all features to a common dimension.
    4. Uses a learnable gating mechanism to weight the contribution of each scale from each backbone.
    5. Fuses via weighted sum and classifies.
    
    This leverages the complementary nature of the two architectures:
    - EfficientNet: Strong at efficiency and depth.
    - RegNet: Strong at scale and width, often captures different texture details.
    """
    def __init__(self, eff_dims, reg_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_eff = len(eff_dims)
        self.num_reg = len(reg_dims)
        
        # Projectors for EfficientNet features
        self.eff_projectors = nn.ModuleList()
        for dim in eff_dims:
            self.eff_projectors.append(nn.Sequential(
                nn.Conv2d(dim, out_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            ))
        
        # Projectors for RegNet features
        self.reg_projectors = nn.ModuleList()
        for dim in reg_dims:
            self.reg_projectors.append(nn.Sequential(
                nn.Conv2d(dim, out_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            ))
        
        # Gating Mechanism
        # We create a global gating vector that decides the importance of each of the (num_eff + num_reg) feature streams.
        # To make the gate input-dependent, we take the mean-pooled features from all streams, concatenate them, and pass through a small MLP.
        
        # Total number of streams
        total_streams = self.num_eff + self.num_reg
        
        # Gate MLP
        self.gate_mlp = nn.Sequential(
            nn.Linear(out_dim * total_streams, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, total_streams),
            nn.Softmax(dim=1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, eff_maps, reg_maps):
        """
        eff_maps: List of tensors (B, C_i, H_i, W_i) from EfficientNet stages
        reg_maps: List of tensors (B, C_j, H_j, W_j) from RegNet stages
        """
        # Determine target spatial size (use the smallest resolution among all maps to ensure alignment)
        # We will resize all maps to the size of the deepest (smallest) map from EfficientNet (Stage 4)
        # This ensures we have a consistent spatial grid for the weighted sum.
        
        # Find target size
        target_h, target_w = eff_maps[-1].shape[2], eff_maps[-1].shape[3]
        
        projected_maps = []
        
        # Process EfficientNet maps
        for i, fm in enumerate(eff_maps):
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            proj = self.eff_projectors[i](fm)
            projected_maps.append(proj)
            
        # Process RegNet maps
        for j, fm in enumerate(reg_maps):
            if fm.shape[2] != target_h or fm.shape[3] != target_w:
                fm = nn.functional.interpolate(fm, size=(target_h, target_w), mode='bilinear', align_corners=False)
            proj = self.reg_projectors[j](fm)
            projected_maps.append(proj)
            
        # Now we have a list of (B, out_dim, H, W) tensors
        # Compute gates based on global average pooled features
        pooled_feats = []
        for pm in projected_maps:
            pooled_feats.append(torch.nn.functional.adaptive_avg_pool2d(pm, (1, 1)).flatten(1))
        
        # Concatenate pooled features: (B, total_streams * out_dim)
        concat_pooled = torch.cat(pooled_feats, dim=1)
        
        # Generate gates: (B, total_streams)
        gates = self.gate_mlp(concat_pooled)
        
        # Weighted Sum
        # Stack projected maps: (N, B, C, H, W)
        stacked = torch.stack(projected_maps, dim=0)
        
        # Reshape gates to (N, B, 1, 1, 1)
        gates_reshaped = gates.view(-1, 1, 1, 1).permute(1, 0, 2, 3) # Wait, gates is (B, N). We need (N, B, 1, 1, 1)
        # Correct reshape:
        # gates: (B, N) -> (B, N, 1, 1) -> permute to (N, B, 1, 1)
        gates_reshaped = gates.unsqueeze(2).unsqueeze(3).permute(1, 0, 2, 3)
        
        # Weighted sum: (B, C, H, W)
        fused = torch.einsum('nbhw,nbchw->bchw', gates_reshaped, stacked)
        
        # Global Average Pooling
        pooled = torch.nn.functional.adaptive_avg_pool2d(fused, (1, 1)).flatten(1)
        
        return self.classifier(pooled)

# -------------------------------------------------
# Net (Cross-Backbone Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # EfficientNet B3
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1])
        
        # RegNet Y 400MF
        self.backbone_reg = torchvision.models.regnet_y_400mf(weights="DEFAULT")
        self.backbone_reg = nn.Sequential(*list(self.backbone_reg.children())[:-1])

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
            
            # Extract EfficientNet features (Stages 1-4)
            # Indices: 4, 8, 15, 22
            eff_features = []
            x = dummy
            eff_target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_eff):
                x = layer(x)
                if i in eff_target_indices:
                    eff_features.append(x)
            
            if not eff_features:
                eff_features = [x]
            
            # Extract RegNet features (Stages 1-4)
            # RegNet structure:
            # 0: Stem
            # 1: Stage 1 (start)
            # ...
            # We need to probe to find the exact indices or just take the last 4 distinct spatial resolutions.
            # RegNet Y 400MF has 4 stages.
            # Let's capture the output of the stem and each stage.
            # Actually, simpler: capture features at indices that correspond to stage ends.
            # RegNet Y 400MF:
            # stem
            # stage1 (1 block)
            # stage2 (2 blocks)
            # stage3 (2 blocks)
            # stage4 (2 blocks)
            # head
            # Indices in Sequential:
            # 0: Stem
            # 1: Stage 1
            # 2: Stage 2
            # 3: Stage 3
            # 4: Stage 4
            # 5: Head (removed)
            
            reg_features = []
            x = dummy
            reg_target_indices = [0, 1, 2, 3] # Stem, S1, S2, S3. We skip S4 to keep resolution higher? Or include S4?
            # Let's include S4 as well if it exists.
            # RegNet Y 400MF has 5 children (Stem + 4 stages).
            # Let's capture indices 0, 1, 2, 3, 4 if available.
            
            for i, layer in enumerate(self.backbone_reg):
                x = layer(x)
                if i in [0, 1, 2, 3, 4]:
                    reg_features.append(x)
            
            if not reg_features:
                reg_features = [x]
            
            # Get dimensions
            eff_dims = [f.shape[1] for f in eff_features]
            reg_dims = [f.shape[1] for f in reg_features]
            
            # Build Fusion Head
            out_dim = 256
            
            self.fusion_head = CrossBackboneGatedFusion(
                eff_dims=eff_dims,
                reg_dims=reg_dims,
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
        
        # Extract EfficientNet features
        eff_features = []
        h = x
        eff_target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_eff):
            h = layer(h)
            if i in eff_target_indices:
                eff_features.append(h)
        
        if not eff_features:
            eff_features = [h]
            
        # Extract RegNet features
        reg_features = []
        h = x
        reg_target_indices = [0, 1, 2, 3, 4]
        
        for i, layer in enumerate(self.backbone_reg):
            h = layer(h)
            if i in reg_target_indices:
                reg_features.append(h)
        
        if not reg_features:
            reg_features = [h]
            
        if is_probing:
            # Return a dummy tensor for probing
            return adaptive_pool_flatten(eff_features[-1])
        
        # Fuse using Cross-Backbone Gated Fusion
        return self.fusion_head(eff_features, reg_features)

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