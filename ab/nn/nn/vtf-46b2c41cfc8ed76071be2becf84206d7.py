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
# Lightweight Feature Extractor (Donor-inspired: DarkNet-style stages + Inception branches)
# -------------------------------------------------
class DarkNetInceptionBlock(nn.Module):
    """
    A compact block combining DarkNet-style convs with Inception-style multi-branching.
    Captures diverse spatial frequencies with low parameter count.
    """
    def __init__(self, in_channels, out_channels, dropout_prob=0.0):
        super().__init__()
        # Branch 1: 1x1 conv (pointwise)
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        
        # Branch 2: 3x3 conv (standard)
        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        
        # Branch 3: 5x5 dilated conv (larger receptive field, low cost)
        # Note: 5x5 with dilation 2 has effective size 9. Padding 4 ensures size preservation.
        self.b3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        
        # Branch 4: MaxPool -> 1x1 (contextual)
        self.b4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        x1 = self.b1(x)
        x2 = self.b2(x)
        x3 = self.b3(x)
        x4 = self.b4(x)
        # Safety check: Ensure all branches produce same spatial dimensions
        # If mismatch occurs (e.g. due to odd dimensions or unexpected padding behavior),
        # we align them to the minimum size to prevent crashes.
        min_h = min(x1.shape[2], x2.shape[2], x3.shape[2], x4.shape[2])
        min_w = min(x1.shape[3], x2.shape[3], x3.shape[3], x4.shape[3])
        
        x1 = x1[:, :, :min_h, :min_w]
        x2 = x2[:, :, :min_h, :min_w]
        x3 = x3[:, :, :min_h, :min_w]
        x4 = x4[:, :, :min_h, :min_w]
        
        out = torch.cat([x1, x2, x3, x4], dim=1)
        out = self.dropout(out)
        return out

class MultiScaleFeatureStream(nn.Module):
    """
    A lightweight CNN stream that extracts multi-scale features from raw input.
    Uses DarkNet-Inception blocks with pooling to reduce spatial dimensions.
    """
    def __init__(self, in_channels, out_channels, dropout_prob):
        super().__init__()
        # Stage 1: 256x256 -> 128x128
        self.stage1 = nn.Sequential(
            DarkNetInceptionBlock(in_channels, 128, dropout_prob),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Stage 2: 128x128 -> 64x64
        self.stage2 = nn.Sequential(
            DarkNetInceptionBlock(128, 256, dropout_prob),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Stage 3: 64x64 -> 32x32
        self.stage3 = nn.Sequential(
            DarkNetInceptionBlock(256, out_channels, dropout_prob),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x

# -------------------------------------------------
# Net (Tri-Stream Fusion: EfficientNet-B3 + RegNetY-400MF + MultiScale Feature Stream)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "TriStream_EffB3_RegNetY_MultiScale"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Stream 1: EfficientNet-B3 (Strong pretrained, high capacity)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Stream 2: RegNet-Y-400MF (Different architecture family, strong pretrained)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Stream 3: MultiScale Feature Stream (Freshly initialized, captures high-freq details)
        # Input: 3 channels (256x256)
        # Output: 128 channels, spatial size reduced by 8x (32x32)
        self.light_stream = MultiScaleFeatureStream(3, 128, dropout_prob)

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
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.train()

    def _init_params(self):
        for m in self.light_stream.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. EfficientNet-B3
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. RegNet-Y-400MF
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # 3. MultiScale Feature Stream
        f_c = self.light_stream(x)
        f_c = adaptive_pool_flatten(f_c)
        
        # Fusion
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        
        if is_probing:
            return fused
            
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