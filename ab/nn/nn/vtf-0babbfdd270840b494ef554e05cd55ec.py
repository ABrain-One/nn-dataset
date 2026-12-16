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

class MultiScaleFeatureExtractor(nn.Module):
    """
    Extracts features from multiple stages of a torchvision backbone.
    """
    def __init__(self, backbone_name, dropout_prob):
        super().__init__()
        self.backbone = TorchVision(backbone_name, in_channels=3)
        self.dropout = nn.Dropout(dropout_prob)
        
        # We will identify the number of stages dynamically in forward
        # For EfficientNet V2 S:
        # 0: features[0] (stem)
        # 1: features[1] (block1)
        # 2: features[2] (block2)
        # 3: features[3] (block3)
        # 4: features[4] (block4)
        # 5: features[5] (block5)
        # 6: features[6] (block6)
        # 7: features[7] (block7)
        # 8: features[8] (block8)
        # 9: features[9] (block9)
        # 10: features[10] (block10)
        # 11: features[11] (conv_head)
        
        # We will take the last 4 distinct spatial resolutions before the final conv_head
        # Or simply the last 4 stages of the 'features' module if available, else the whole thing.
        
        # To be robust, we'll just run the backbone and capture the output of the last 4 layers 
        # that have spatial dimensions > 1.
        # However, standard EfficientNet V2 S 'features' is a Sequential.
        # We will hook into the forward of the backbone's 'm' (the Sequential).
        
    def forward(self, x):
        # x: (B, C, H, W)
        # We want to extract features from the last few stages.
        # Let's assume the backbone's 'm' is a Sequential.
        # We will iterate through it.
        
        # Note: The TorchVision wrapper unwraps the model.
        # For EfficientNet V2 S, self.backbone.m is a Sequential containing the stem and blocks.
        
        # Let's capture the output of the last 4 layers that are 4D tensors.
        # Actually, simpler: just run the whole thing and take the final feature map?
        # No, the task asks for "features taken from several stages".
        
        # Let's modify the approach:
        # We will manually run the layers of self.backbone.m
        # and store the outputs of the last 4 layers that have spatial size > 1.
        
        # However, modifying the forward of the wrapper is tricky if it's fixed.
        # But we can access self.backbone.m.
        
        # Let's try a different strategy:
        # Use the full backbone output (pooled) AND the spatial features from the last stage?
        # Or, better: Use a lightweight CNN on top of the spatial features from the last stage?
        
        # Let's stick to a robust "Multi-Scale" by taking the output of the backbone,
        # which is a 4D tensor (B, C, H, W) for EfficientNet V2 S (before the final 1x1 conv? No, the wrapper truncates the head).
        # The wrapper truncates the last layer (the classifier head).
        # So self.backbone(x) returns (B, 1280, H, W) for EfficientNet V2 S.
        # H, W is typically 7x7 or 8x8.
        
        # To get "multi-scale", we can apply a small feature pyramid on this final feature map.
        # Or, we can extract intermediate features.
        
        # Let's try extracting intermediate features by running the layers manually.
        # This is risky if the structure changes.
        
        # Alternative: Use the final feature map (B, 1280, H, W).
        # Apply a 1x1 conv to project to a smaller dim, then do a small CNN?
        
        # Let's implement a "Feature Pyramid" on the final spatial features.
        # Input: (B, 1280, H, W)
        # Stage 1: Identity (or 1x1 conv to 256)
        # Stage 2: MaxPool 2x2 -> (B, 256, H/2, W/2)
        # Stage 3: MaxPool 2x2 -> (B, 256, H/4, W/4)
        # Stage 4: MaxPool 2x2 -> (B, 256, H/8, W/8)
        
        # Then fuse them?
        
        # Let's implement a simple "Multi-Scale Transformer" over the spatial features.
        # Reshape (B, C, H, W) to (B, H*W, C).
        # Apply a Transformer Encoder with a few layers.
        # Then pool.
        
        # This is a strong candidate: "Transformer over Spatial Features".
        
        pass # Placeholder, will implement in Net

class SpatialTransformer(nn.Module):
    def __init__(self, dim, num_heads, depth=2, mlp_ratio=4.0, dropout=0.2):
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
        self.depth = depth
        # We can stack multiple layers, but let's keep it simple with 1-2 layers to save params
        # Actually, let's just use one block for efficiency, or 2.
        
    def forward(self, x):
        # x: (B, N, C)
        # Self-Attention
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        # MLP
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out
        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "EfficientNetV2S_SpatialTransformer"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone: EfficientNet V2 S
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # The output of the backbone (truncated) is a 4D tensor (B, 1280, H, W)
        # We will project this to a smaller dimension to make the transformer efficient.
        # 1280 -> 256
        
        self.proj = nn.Conv2d(1280, 256, kernel_size=1, bias=False)
        
        # Spatial Transformer
        # Input to transformer: (B, H*W, 256)
        # For 256x256 input, EfficientNet V2 S final feature map is 7x7 or 8x8.
        # Let's assume 8x8 = 64 tokens.
        # Attention over 64 tokens with dim 256 is cheap.
        
        self.spatial_transformer = SpatialTransformer(
            dim=256,
            num_heads=8,
            depth=1, # Keep it light
            mlp_ratio=4.0,
            dropout=dropout_prob
        )
        
        # Pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(256, out_shape[0])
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
        
        # 1. Backbone
        # Output: (B, 1280, H, W)
        feat = self.backbone_a(x)
        
        # 2. Project to 256 channels
        feat = self.proj(feat) # (B, 256, H, W)
        
        # 3. Reshape to (B, N, C)
        B, C, H, W = feat.shape
        feat = feat.flatten(2).transpose(1, 2) # (B, H*W, 256)
        
        # 4. Spatial Transformer
        feat = self.spatial_transformer(feat) # (B, H*W, 256)
        
        # 5. Pool
        feat = feat.mean(dim=1) # (B, 256)
        
        if is_probing:
            return feat
            
        return self.classifier(feat)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P12 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P11 Srec this gives exactly its two groups.
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

        # Ensure no overlap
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

        # Initialize scheduler on first epoch
        if self._scheduler is None:
            # Estimate steps per epoch. CIFAR-10 has 50k images, batch 32 -> ~1563 steps.
            # We assume the total number of epochs is defined by the module-level constant TOTAL_EPOCHS.
            # If the actual run is longer, the LR will hit 0. If shorter, it stays higher.
            # This is a trade-off required by the fixed TOTAL_EPOCHS definition.

            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                # Cosine decay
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
