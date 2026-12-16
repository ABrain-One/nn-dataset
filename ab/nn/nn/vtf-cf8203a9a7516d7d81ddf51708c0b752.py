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
# New Architecture Components: Multi-Scale Transformer Fusion
# -------------------------------------------------

class TransformerBlock(nn.Module):
    """
    Standard Transformer Encoder Block (Self-Attention + FFN).
    """
    def __init__(self, dim, num_heads=4, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # Self Attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # FFN
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out
        return x

class MultiScaleTransformerFusion(nn.Module):
    """
    Takes features from multiple stages of a backbone (multi-scale),
    projects them to a common dimension, treats them as a sequence of tokens,
    and fuses them using a Transformer Encoder.
    """
    def __init__(self, dims, num_classes, dropout=0.2, dim=256, depth=2, num_heads=4):
        super().__init__()
        self.num_stages = len(dims)
        
        # Project each stage's pooled feature to common dim
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_i, dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for dim_i in dims
        ])
        
        # Positional Embeddings for the stages (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_stages, dim) * 0.02)
        
        # Transformer Encoder
        self.transformer = nn.ModuleList([
            TransformerBlock(dim, num_heads, dropout) for _ in range(depth)
        ])
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes)
        )

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, C, H, W)
        """
        B = features_list[0].shape[0]
        
        # 1. Pool and Project
        tokens = []
        for i, feat in enumerate(features_list):
            # Global Average Pool
            pooled = adaptive_pool_flatten(feat) # (B, C)
            # Project
            proj = self.projectors[i](pooled) # (B, dim)
            tokens.append(proj.unsqueeze(1)) # (B, 1, dim)
        
        # Stack tokens: (B, N_stages, dim)
        x = torch.cat(tokens, dim=1)
        
        # 2. Add Positional Embeddings
        x = x + self.pos_embed
        
        # 3. Transformer Fusion
        for layer in self.transformer:
            x = layer(x)
            
        # 4. Pool the fused sequence (Mean Pool over stages)
        x = x.mean(dim=1) # (B, dim)
        
        # 5. Classify
        return self.classifier(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_Transformer_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbone: EfficientNet-B2 ---
        # We use the full model to extract multi-scale features.
        # EfficientNet-B2 has 8 feature blocks.
        # We extract features after blocks 1, 3, 5, 7 (stages 2, 3, 4, 5).
        self.backbone = torchvision.models.efficientnet_b2(weights="DEFAULT")
        self.backbone.to(device)
        
        # We need to manually iterate through the features to capture intermediate outputs.
        # The backbone's 'features' is an nn.Sequential.
        
        # --- Infer Dimensions ---
        # We need to know the channel dimensions of the extracted features to build the projectors.
        # We will do a dummy pass to get the dims.
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(device)
        
        dims = []
        with torch.no_grad():
            h = dummy
            # EfficientNet features structure:
            # 0: Conv2d (Stem)
            # 1: MBConv (Stage 1)
            # 2: MBConv (Stage 2)
            # 3: MBConv (Stage 3)
            # 4: MBConv (Stage 4)
            # 5: MBConv (Stage 5)
            # 6: MBConv (Stage 6)
            # 7: MBConv (Stage 7)
            
            # We want to capture after index 1, 3, 5, 7.
            for i, layer in enumerate(self.backbone.features):
                h = layer(h)
                if i in [1, 3, 5, 7]:
                    dims.append(h.shape[1])
                    
        # --- Build Fusion Head ---
        # Use a moderate dimension for the transformer to keep params low.
        # 4 stages.
        self.fusion_head = MultiScaleTransformerFusion(
            dims=dims,
            num_classes=num_classes,
            dropout=dropout_prob,
            dim=256,
            depth=2,
            num_heads=4
        ).to(device)

        # --- Parameter Count Check & AMP ---
        param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if param_count > 20_000_000:
            self.use_amp = True

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 3:
            x = x.unsqueeze(0)
            
        # Ensure 4D and correct size (interpolate if needed, though training is 256x256)
        if x.shape[2] != 256 or x.shape[3] != 256:
            x = nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)

        # Extract Multi-Scale Features
        features = []
        h = x
        for i, layer in enumerate(self.backbone.features):
            h = layer(h)
            if i in [1, 3, 5, 7]:
                features.append(h)
                
        if is_probing:
            # Return concatenated pooled features for dimension check (though we built head in init)
            pooled = [adaptive_pool_flatten(f) for f in features]
            return torch.cat(pooled, dim=1)
            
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