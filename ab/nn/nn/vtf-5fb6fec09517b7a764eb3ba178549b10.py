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


# -------------------------------------------------
# Helpers
# -------------------------------------------------
class TorchVision(nn.Module):
    """
    Wrapper for torchvision models.
    - Removes the final classification head (truncate=1).
    - Handles input channel adaptation (identity for 3).
    """
    def __init__(self, model_name: str, weights: str = "DEFAULT", in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Identity() if in_channels == 3 else nn.Conv2d(in_channels, 3, kernel_size=1)
        
        # Robust instantiation
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model_name](pretrained=bool(weights))
        
        # Remove head
        # EfficientNet: features + classifier
        # ResNet: conv1, bn1, layer1-4, avgpool, fc
        # ViT: embeddings, encoder, head
        # We assume the last module is the classifier.
        layers = list(self.m.children())
        # Filter out auxiliary layers if present (EfficientNet has 'aux' sometimes in older versions or specific configs, but usually features/classifier)
        # For standard torchvision models, the last child is the classifier.
        if len(layers) > 0:
            self.m = nn.Sequential(*layers[:-1])
        else:
            self.m = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))


class ChannelAdapter(nn.Module):
    """Adapts channel count and spatial size to a target."""
    def __init__(self, in_ch, out_ch, target_hw=7):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.target_hw = target_hw

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        # Resize to target spatial dimensions
        if x.shape[-2] != self.target_hw or x.shape[-1] != self.target_hw:
            x = F.adaptive_avg_pool2d(x, (self.target_hw, self.target_hw))
        return x


class FusionHead(nn.Module):
    """
    Fuses multiple feature vectors.
    Uses a small MLP with dropout.
    """
    def __init__(self, input_dim, output_dim, dropout_rate=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(input_dim // 2, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)


# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_rate = float(prm.get('dropout', 0.1))
        
        # Input channels
        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Backbones
        # Using EfficientNet-B2 (14M params) and ConvNeXt-Tiny (28M params - wait, too big?)
        # Let's check sizes:
        # EfficientNet-B0: 5.3M
        # EfficientNet-B1: 7.8M
        # EfficientNet-B2: 14.0M
        # EfficientNet-B3: 16.7M
        # ConvNeXt-Tiny: 28.6M (Too big if combined with another)
        # ResNet50: 25.6M (Too big if combined with another)
        # ViT-B/16: 86M (Too big)
        # Swin-T: 28M (Too big)
        
        # Strategy: Use two mid-sized backbones that are distinct.
        # Backbone A: EfficientNet-B2 (14.0M)
        # Backbone B: ResNet18 (11.7M)
        # Total: ~25.7M. Plus head. Under 30M.
        
        self.backbone_a = TorchVision("efficientnet_b2", in_channels=in_ch).to(device)
        self.backbone_b = TorchVision("resnet18", in_channels=in_ch).to(device)
        
        # Feature extraction
        # EfficientNet-B2 features output: [B, 1408, H, W] (H,W depends on input, usually 7x7 for 224)
        # ResNet18 features output: [B, 512, H, W] (H,W usually 7x7)
        
        # We adapt both to a common spatial size (7x7) and channel count (512) to allow spatial fusion.
        self.adapter_a = ChannelAdapter(1408, 512, target_hw=7)
        self.adapter_b = ChannelAdapter(512, 512, target_hw=7)
        
        # Fusion: Concatenate spatially, then process with a lightweight CNN block, then pool.
        # This preserves spatial info better than just pooling each separately.
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(p=dropout_rate)
        )
        
        # Classifier
        # Input dim: 512 (from pool)
        self.classifier = FusionHead(512, out_shape[0], dropout_rate=dropout_rate)
        
        # Initialize new parameters
        self._init_new_params()
        
        # Prepare scaler
        self._scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _init_new_params(self):
        # Iterate over named modules to check the path
        for name, module in self.named_modules():
            # Skip backbones entirely (they are pretrained)
            if name.startswith("backbone"):
                continue
                
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                else:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure 4D
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        
        # Extract features
        feat_a = self.backbone_a(x) # [B, 1408, H, W]
        feat_b = self.backbone_b(x) # [B, 512, H, W]
        
        # Adapt to common space
        feat_a = self.adapter_a(feat_a) # [B, 512, 7, 7]
        feat_b = self.adapter_b(feat_b) # [B, 512, 7, 7]
        
        # Fuse
        fused = torch.cat([feat_a, feat_b], dim=1) # [B, 1024, 7, 7]
        fused = self.fusion_conv(fused) # [B, 512, 7, 7]
        
        # Pool
        pooled = F.adaptive_avg_pool2d(fused, (1, 1)).flatten(1) # [B, 512]
        
        # Classify
        out = self.classifier(pooled)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P13 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P4 B (record + recipe) this gives exactly its two groups.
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