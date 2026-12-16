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
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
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
# Inception-Style Lightweight Stream (from Donor A concept, adapted)
# -------------------------------------------------
class InceptionLight(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        # Branch 1: 1x1
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU()
        )
        # Branch 2: 1x1 -> 3x3
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU(),
            nn.Conv2d(out_ch // 4, out_ch // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU()
        )
        # Branch 3: MaxPool -> 1x1
        self.b3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU()
        )
        # Branch 4: 1x1 -> 5x5 (reduced) -> 3x3? No, let's do 1x1 -> 5x5 is heavy. 
        # Let's do 1x1 -> 3x3 -> 3x3? No, keep it light.
        # Branch 4: 1x1 -> 3x3 (stride 1)
        self.b4 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU(),
            nn.Conv2d(out_ch // 4, out_ch // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU()
        )
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x1 = self.b1(x)
        x2 = self.b2(x)
        x3 = self.b3(x)
        x4 = self.b4(x)
        out = torch.cat([x1, x2, x3, x4], dim=1)
        out = self.dropout(out)
        return out

class LightInceptionStream(nn.Module):
    def __init__(self, in_ch, out_ch, dropout):
        super().__init__()
        # Stage 1: Inception Block
        self.incep1 = InceptionLight(in_ch, out_ch, dropout)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Stage 2: Inception Block
        self.incep2 = InceptionLight(out_ch, out_ch, dropout)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.incep1(x)
        x = self.pool1(x)
        x = self.incep2(x)
        x = self.pool2(x)
        return x

# -------------------------------------------------
# Net (Tri-Stream Fusion: EffB3 + RegNetY + Light Inception)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "TriStream_EffB3_RegNetY_Inception"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Stream 1: EfficientNet-B3 (Strong pretrained)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Stream 2: RegNet-Y-400MF (Different family, strong pretrained)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Stream 3: Lightweight Inception Stream (Freshly initialized, captures high-freq details)
        # Input: 3 channels (256x256)
        # Output: 128 channels, spatial size reduced by 4x (64x64)
        self.light_stream = LightInceptionStream(3, 128, dropout_prob)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            H = in_shape[2] if len(in_shape)==4 else in_shape[1]
            W = in_shape[3] if len(in_shape)==4 else in_shape[2]
            # Use a smaller dummy for probing to save memory, as adaptive pool handles it
            # But backbones need enough resolution. 224x224 is safe.
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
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
        
        # 3. Light Inception Stream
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