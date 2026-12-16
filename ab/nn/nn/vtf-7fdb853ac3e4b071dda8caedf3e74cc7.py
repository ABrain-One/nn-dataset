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
# New Architecture: Multi-Scale Transformer Fusion
# -------------------------------------------------

class MultiScaleTransformerFusion(nn.Module):
    """
    Fuses features from multiple scales using a Transformer Encoder.
    Each scale is treated as a sequence of spatial tokens.
    """
    def __init__(self, dims_list, num_classes, dropout=0.2, common_dim=256, num_heads=8, num_layers=2):
        super().__init__()
        self.dims_list = dims_list
        self.num_scales = len(dims_list)
        
        # Project each scale to common_dim
        self.projectors = nn.ModuleList([
            nn.Linear(dim, common_dim) for dim in dims_list
        ])
        
        # Positional embeddings (learnable) for each scale
        # We assume max spatial size is 14x14 = 196 tokens. We'll pad/truncate to this.
        self.max_tokens = 196 
        self.pos_embed = nn.Parameter(torch.zeros(self.max_tokens, common_dim))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=common_dim, 
            nhead=num_heads, 
            dim_feedforward=common_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(common_dim),
            nn.Dropout(dropout),
            nn.Linear(common_dim, num_classes)
        )

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, C, H, W)
        """
        B = features_list[0].shape[0]
        
        # Process each scale
        sequences = []
        for i, feat in enumerate(features_list):
            # Flatten spatial dimensions: (B, C, H, W) -> (B, H*W, C)
            x = feat.flatten(2).permute(0, 2, 1)
            
            # Project to common_dim
            x = self.projectors[i](x)
            
            # Pad or truncate to max_tokens
            L = x.shape[1]
            if L < self.max_tokens:
                pad_len = self.max_tokens - L
                x = torch.nn.functional.pad(x, (0, 0, 0, pad_len))
            else:
                x = x[:, :self.max_tokens, :]
            
            # Add positional embedding
            x = x + self.pos_embed.unsqueeze(0)
            
            sequences.append(x)
        
        # Concatenate all sequences into one long sequence
        # (B, N_scales * max_tokens, common_dim)
        all_tokens = torch.cat(sequences, dim=1)
        
        # Transformer Encoder
        # Note: TransformerEncoder expects (N, L, D) or (B, L, D) with batch_first=True
        encoded = self.transformer(all_tokens)
        
        # Global Average Pooling over all tokens
        pooled = encoded.mean(dim=1)
        
        return self.classifier(pooled)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]
        
        # Backbone: EfficientNet-B2 (Strong, efficient)
        # We will extract multi-scale features from it.
        self.backbone = torchvision.models.efficientnet_b2(weights="DEFAULT")
        
        # Move backbone to device
        self.backbone.to(device)
        
        # We need to extract features from specific stages.
        # EfficientNet-B2 structure:
        # features: Sequential of 8 blocks
        # We want features after block 1 (16ch), 3 (24ch), 5 (40ch), 7 (112ch/320ch?)
        # Let's probe to get the actual dimensions and spatial sizes.
        
        self.infer_dimensions(in_shape, num_classes, dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes, dropout_prob):
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        # Extract features
        feats = self._extract_features(dummy)
        
        # Get channel dimensions
        dims = [f.shape[1] for f in feats]
        
        # Build Fusion Head
        self.fusion_head = MultiScaleTransformerFusion(dims, num_classes, dropout_prob)
        
        # Initialize new parameters
        for m in self.fusion_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Parameter):
                nn.init.normal_(m, mean=0.0, std=0.02)

    def _extract_features(self, x):
        """
        Extract multi-scale features from EfficientNet-B2.
        We take outputs after blocks 1, 3, 5, 7.
        """
        feats = []
        h = x
        # EfficientNet features are a Sequential.
        # We iterate through them.
        for i, layer in enumerate(self.backbone.features):
            h = layer(h)
            # Capture features after specific blocks
            if i in [1, 3, 5, 7]:
                feats.append(h)
        return feats

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 3:
            x = x.unsqueeze(0)
            
        # Ensure 4D
        if x.shape[2] != 256 or x.shape[3] != 256:
            x = nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)

        feats = self._extract_features(x)
        
        if is_probing:
            # Return concatenated pooled features for dimension check
            pooled = [adaptive_pool_flatten(f) for f in feats]
            return torch.cat(pooled, dim=1)
            
        return self.fusion_head(feats)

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