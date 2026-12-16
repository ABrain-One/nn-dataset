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
# DONOR A IDEA: Basic Residual Block with BatchNorm and ReLU (Simple, robust feature extraction)
# We adapt this into a lightweight "Refinement Block" to process backbone features.
# -------------------------------------------------
class RefinementBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout_prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu2(out)
        out = self.dropout(out)
        return out

# -------------------------------------------------
# DONOR B IDEA: DarkNet-style alternating Pointwise/Depthwise (1x1 and 3x3) with LeakyReLU
# We use this pattern to create a "DarkNet-Style" stream that processes the EfficientNet features.
# -------------------------------------------------
class DarkNetUnit(nn.Module):
    def __init__(self, in_channels, out_channels, pointwise=False, alpha=0.1):
        super().__init__()
        self.activation = nn.LeakyReLU(negative_slope=alpha, inplace=True)
        if pointwise:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
                self.activation
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                self.activation
            )

    def forward(self, x):
        return self.conv(x)

class DarkNetStage(nn.Module):
    def __init__(self, in_channels, out_channels, num_units, alpha=0.1):
        super().__init__()
        self.units = nn.ModuleList()
        curr_ch = in_channels
        for i in range(num_units):
            # Alternate between 3x3 and 1x1 (DarkNet style)
            is_pointwise = (i % 2 == 1)
            self.units.append(DarkNetUnit(curr_ch, out_channels, pointwise=is_pointwise, alpha=alpha))
            curr_ch = out_channels
        # Use adaptive pooling to handle any spatial size safely
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        for unit in self.units:
            x = unit(x)
        # Flatten after adaptive pooling to avoid dimension errors
        x = self.pool(x)
        return x.flatten(1)

# -------------------------------------------------
# Net (Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "EffNetB0_DarkNet_ResRefine_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))

        # --- Backbone A: EfficientNet B0 (Lighter backbone to fit parameter budget) ---
        # EfficientNet B0 has ~4M params.
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)

        # EfficientNet B0 outputs 1280 channels.
        feat_channels = 1280

        # --- Stream B: DarkNet-style processing of EfficientNet features ---
        # Stage 1: 1280 -> 512 (2 units: 3x3 then 1x1)
        self.darknet_stage1 = DarkNetStage(feat_channels, 512, num_units=2, alpha=0.1)
        # Stage 2: 512 -> 256 (2 units: 3x3 then 1x1)
        self.darknet_stage2 = DarkNetStage(512, 256, num_units=2, alpha=0.1)

        # --- Stream C: Residual Refinement of EfficientNet features (Donor A idea) ---
        # We take the same EfficientNet features and apply a ResNet-style refinement block.
        # This provides a different perspective on the same features.
        self.refine_block1 = RefinementBlock(feat_channels, 512, stride=1, dropout_prob=dropout_prob)
        self.refine_block2 = RefinementBlock(512, 256, stride=1, dropout_prob=dropout_prob)
        # Use adaptive pooling for safety
        self.refine_pool = nn.AdaptiveAvgPool2d(1)

        # --- Classifier ---
        # We fuse:
        # 1. Raw EfficientNet features (pooled) - 1280
        # 2. DarkNet-processed features (pooled) - 256
        # 3. Residual-Refined features (pooled) - 256
        # Total input dim: 1280 + 256 + 256 = 1792
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Backbone A: EfficientNet B0
        feat_a = self.backbone_a(x)
        if feat_a.dim() == 2:
            feat_a = feat_a.unsqueeze(-1).unsqueeze(-1)
        
        # Ensure spatial size is at least 2x2 for pooling in DarkNet/Refine streams
        if feat_a.shape[-1] < 2:
            feat_a = torch.nn.functional.interpolate(feat_a, size=(2, 2), mode='nearest')
        
        # Raw features (pooled)
        f_raw = adaptive_pool_flatten(feat_a)
        
        # 2. DarkNet Stream (Donor B idea)
        # DarkNetStage now outputs flattened features
        f_dark = self.darknet_stage1(feat_a)
        f_dark = self.darknet_stage2(f_dark.view(f_dark.shape[0], 512, 1, 1))
        
        # 3. Residual Refinement Stream (Donor A idea)
        x_ref = self.refine_block1(feat_a)
        x_ref = self.refine_block2(x_ref)
        x_ref = self.refine_pool(x_ref)
        f_ref = x_ref.flatten(1)
        
        # Fusion
        fused = torch.cat([f_raw, f_dark, f_ref], dim=1)
        if is_probing: return fused
        return self.classifier(fused)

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