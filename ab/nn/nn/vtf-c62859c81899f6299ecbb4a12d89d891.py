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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Architecture Components
# -------------------------------------------------

class SpatialAttentionBlock(nn.Module):
    """
    Lightweight Transformer Encoder layer for spatial features.
    Input: (B, C, H, W)
    Output: (B, C, H, W)
    """
    def __init__(self, dim, num_heads, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        # Reshape to (B, N, C)
        x_flat = x.flatten(2).transpose(1, 2)
        
        # Self-Attention
        attn_out, _ = self.attn(self.norm1(x_flat), self.norm1(x_flat), self.norm1(x_flat))
        x_flat = x_flat + attn_out
        
        # FFN
        ffn_out = self.mlp(self.norm2(x_flat))
        x_flat = x_flat + ffn_out
        
        # Reshape back to (B, C, H, W)
        x_out = x_flat.transpose(1, 2).reshape(B, C, H, W)
        return x_out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "EfficientNetV2S_MultiScale_SpatialTransformer"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone: EfficientNet-V2-S
        # We keep the full backbone to access intermediate features via hooks.
        # However, the TorchVision wrapper unwraps and truncates.
        # To get multi-scale features, we need to hook into the 'features' module of the original model.
        # Since the wrapper replaces self.m with a Sequential of layers (excluding head),
        # we can iterate through self.backbone_a.m to get intermediate outputs.
        
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # EfficientNet-V2-S output channels for the last feature map is 1280.
        # We project this to a smaller dimension for the Transformer to be efficient.
        # 1280 -> 256
        self.proj = nn.Conv2d(1280, 256, kernel_size=1, bias=False)
        
        # Spatial Transformer over the final feature map
        # Input spatial size for 256x256 input with V2-S (stride 32) is 8x8.
        # Tokens: 64. Dim: 256.
        self.spatial_transformer = SpatialAttentionBlock(
            dim=256,
            num_heads=8,
            dropout=dropout_prob,
            mlp_ratio=4.0
        )
        
        # We also want a "Global" branch to capture holistic info, 
        # and a "Local" branch from the Transformer.
        
        # Classifier
        # Input: Global (256) + Local (256*64) ? 
        # Let's just use the mean of the Transformer output for the main path, 
        # but also keep a global average pool of the projected features.
        
        # Let's fuse:
        # 1. Projected Feature Map (B, 256, H, W)
        # 2. Transformer Output (B, 256, H, W)
        # We can just take the Transformer output, pool it, and use that.
        # Or concat Global Pool of Proj and Global Pool of Transformer.
        
        # Let's do:
        # feat_proj = Proj(FinalFeat)
        # feat_trans = Transformer(feat_proj)
        # global_trans = MeanPool(feat_trans)
        # global_proj = MeanPool(feat_proj)
        # fused = cat(global_trans, global_proj) -> (B, 512)
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Run backbone
        # The wrapper returns the output of the last layer in the Sequential.
        # For EfficientNetV2, this is the feature map (B, 1280, H, W).
        feat_map = self.backbone_a(x)
        
        # Ensure it's 4D
        if feat_map.dim() == 2:
            # This shouldn't happen for V2-S with truncate=1, but just in case
            feat_map = feat_map.unsqueeze(-1).unsqueeze(-1)
        
        # 2. Project to 256 channels
        feat_proj = self.proj(feat_map) # (B, 256, H, W)
        
        # 3. Spatial Transformer
        feat_trans = self.spatial_transformer(feat_proj) # (B, 256, H, W)
        
        # 4. Pooling
        global_proj = torch.nn.functional.adaptive_avg_pool2d(feat_proj, (1, 1)).flatten(1)
        global_trans = torch.nn.functional.adaptive_avg_pool2d(feat_trans, (1, 1)).flatten(1)
        
        # 5. Fusion
        fused = torch.cat([global_proj, global_trans], dim=1) # (B, 512)
        
        if is_probing:
            return fused
            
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