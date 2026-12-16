import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
import gc

# --- restored from the model to improve (used but not defined in the design) ---
from torch.amp import autocast, GradScaler

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)


# --- restored from the model to improve (used but not defined in the design) ---

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }


# -------------------------------------------------
# Helper: TorchVision Wrapper
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model_name: str, in_channels: int = 3):
        super().__init__()
        # Load model
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights="DEFAULT")
        else:
            self.model = getattr(torchvision.models, model_name)(pretrained=True)
        
        # Handle input channels if necessary (though we assume 3)
        if in_channels != 3:
            # Simple 1x1 conv adapter
            self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1)
        else:
            self.adapter = nn.Identity()
            
        # Unwrap to get the feature extractor (Sequential)
        # Standard torchvision models:
        # ResNet: features is a Sequential
        # EfficientNet: features is a Sequential
        # ViT: needs special handling, but we stick to CNNs for robustness in this wrapper
        # We assume the model has a 'features' attribute which is a Sequential
        if hasattr(self.model, 'features'):
            self.features = self.model.features
        else:
            # Fallback: try to find a Sequential module
            for name, module in self.model.named_children():
                if isinstance(module, nn.Sequential):
                    self.features = module
                    break
            else:
                raise ValueError(f"Could not find features in {model_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.adapter(x)
        return self.features(x)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Input shape: (C, H, W) or (B, C, H, W)
        if len(in_shape) == 3:
            C, H, W = in_shape
        else:
            _, C, H, W = in_shape
            
        # 1. Backbone: EfficientNet V2 S
        # We store it in self.backbone_a
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=C).to(device)
        
        # 2. Probe to get intermediate shapes
        # We want to extract features from multiple scales.
        # EfficientNet V2 S 'features' has 20 layers (indices 0-19).
        # Layer 0: Stem (2x downsample)
        # Layer 1-4: First block group (1/4)
        # Layer 5-8: Second block group (1/8)
        # Layer 9-12: Third block group (1/16)
        # Layer 13-16: Fourth block group (1/32)
        # Layer 17-19: Fifth block group (1/32)
        
        # Let's pick indices that represent distinct scales:
        # Index 4: End of first group (1/4 resolution)
        # Index 8: End of second group (1/8 resolution)
        # Index 12: End of third group (1/16 resolution)
        # Index 19: End of features (1/32 resolution)
        
        self.hook_indices = [4, 8, 12, 19]
        
        # Probe dimensions
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W).to(self.device)
            current = dummy
            self.intermediate_shapes = []
            for i, layer in enumerate(self.backbone_a.features):
                current = layer(current)
                if i in self.hook_indices:
                    self.intermediate_shapes.append(current.shape) # (1, C, H, W)
            
            # Sanity check: ensure we captured all hooks
            if len(self.intermediate_shapes) != len(self.hook_indices):
                # If hooks failed (e.g. wrong layer count), adjust to last available
                num_layers = len(self.backbone_a.features)
                self.hook_indices = sorted(set([num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers - 1]))
                # Re-probe
                current = dummy
                self.intermediate_shapes = []
                for i, layer in enumerate(self.backbone_a.features):
                    current = layer(current)
                    if i in self.hook_indices:
                        self.intermediate_shapes.append(current.shape)
        
        self.train()
        
        # 3. FPN Projectors
        # Project each scale to a common channel count (e.g., 256)
        self.fpn_channels = 256
        self.projectors = nn.ModuleList()
        for shape in self.intermediate_shapes:
            in_ch = shape[1]
            self.projectors.append(nn.Conv2d(in_ch, self.fpn_channels, kernel_size=1, bias=False))
        
        # 4. Fusion: Cross-Attention between scales
        # We align all features to the highest resolution (first hook) using bilinear interpolation.
        # Then we treat them as tokens? No, they are feature maps.
        # Let's use a simple concatenation + CNN fusion, OR a Transformer over the spatial dimensions.
        # Given the size (e.g. 64x64 for 1/4 of 256), a Transformer might be heavy.
        # Let's stick to a strong CNN fusion (FPN style) but with a twist:
        # We concatenate the aligned features and process with a small CNN.
        
        # Determine base size (largest spatial dim)
        # The first hook (index 4) is the largest.
        base_size = self.intermediate_shapes[0][2:]
        
        # Fusion CNN
        # Input: 4 * 256 channels
        self.fusion_cnn = nn.Sequential(
            nn.Conv2d(self.fpn_channels * len(self.hook_indices), self.fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.fpn_channels),
            nn.GELU(),
            nn.Conv2d(self.fpn_channels, self.fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.fpn_channels),
            nn.GELU(),
            nn.Dropout2d(dropout_prob)
        )
        
        # 5. Head
        # Pool the fused map
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_prob),
            nn.Linear(self.fpn_channels, out_shape[0])
        )
        
        # 6. Scaler
        self._scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        current = x
        captured_features = []
        
        for i, layer in enumerate(self.backbone_a.features):
            current = layer(current)
            if i in self.hook_indices:
                captured_features.append(current)
        
        # Ensure we have features
        if not captured_features:
            # Fallback: use the final output
            captured_features = [current]
            # Adjust projectors if needed? This shouldn't happen if hooks are valid.
            # But for safety, if only 1 feature, we just project it.
            # However, our projectors are built for 4.
            # If hooks failed in init, we fixed them.
            # If forward fails, it's a bug.
            pass
        
        # Align to base size (first captured feature's size)
        base_size = captured_features[0].shape[2:]
        
        aligned = []
        for i, feat in enumerate(captured_features):
            proj = self.projectors[i](feat)
            # Upsample to base_size if needed
            if proj.shape[2:] != base_size:
                proj = F.interpolate(proj, size=base_size, mode='bilinear', align_corners=False)
            aligned.append(proj)
        
        # Concatenate
        fused_map = torch.cat(aligned, dim=1) # (B, 4*256, H, W)
        
        # Fuse
        fused_map = self.fusion_cnn(fused_map) # (B, 256, H, W)
        
        # Head
        out = self.head(fused_map)
        
        return out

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
