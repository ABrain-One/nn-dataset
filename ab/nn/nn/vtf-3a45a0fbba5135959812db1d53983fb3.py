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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Custom Fusion Head: CBAM + SE
# -------------------------------------------------
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (7, 9, 11), 'Kernel size must be 7, 9, or 11'
        padding = 3 if kernel_size == 7 else 4
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        return self.sigmoid(out)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction), bias=False),
            nn.GELU(),
            nn.Linear(max(1, channels // reduction), channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x is (B, C, H, W)
        avg_out = self.avg_pool(x)      # (B, C, 1, 1)
        max_out = self.max_pool(x)      # (B, C, 1, 1)
        avg_out = avg_out.flatten(1)    # (B, C)
        max_out = max_out.flatten(1)    # (B, C)
        out = self.sigmoid(self.fc(avg_out) + self.fc(max_out))
        return out.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)

class FusionHead(nn.Module):
    def __init__(self, in_ch_a, in_ch_b, out_ch, dropout_prob):
        super().__init__()
        # Align channels to a common dimension for interaction
        self.proj_a = nn.Conv2d(in_ch_a, out_ch, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(in_ch_b, out_ch, kernel_size=1, bias=False)
        
        # CBAM on the fused spatial features
        self.sa = SpatialAttention(kernel_size=7)
        self.ca = ChannelAttention(out_ch, reduction=16)
        
        # Final refinement
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(p=dropout_prob)
        )
        
        # Classifier
        self.classifier = nn.Linear(out_ch, 10) # Placeholder, will be resized

    def forward(self, x_a, x_b):
        # x_a, x_b are (B, C, H, W)
        x_a = self.proj_a(x_a)
        x_b = self.proj_b(x_b)
        
        # Sum fusion
        x = x_a + x_b
        
        # Spatial Attention
        x = x * self.sa(x)
        # Channel Attention
        x = x * self.ca(x)
        
        # Refine
        x = self.refine(x)
        
        # Pool
        x = adaptive_pool_flatten(x)
        
        return x

# -------------------------------------------------
# Net (Dual-Stream Spatial Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "DualStream_SpatialAttn"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Different inductive bias, texture)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Head ---
        # We need to probe the spatial outputs to build the head correctly.
        # EfficientNet B3 (truncate=1) outputs (B, 1536, 7, 7) typically.
        # RegNetY 400MF (truncate=1) outputs (B, 200, 7, 7) typically.
        # We will probe to be sure.
        
        self.head = None
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        
        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            out_a = self.backbone_a(dummy)
            if out_a.dim() == 2:
                out_a = out_a.unsqueeze(-1).unsqueeze(-1)
            # Ensure spatial is 7x7 for consistent attention
            if out_a.shape[-1] != 7:
                out_a = torch.nn.functional.interpolate(out_a, size=(7, 7), mode='nearest')
            ch_a = out_a.shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            if out_b.shape[-1] != 7:
                out_b = torch.nn.functional.interpolate(out_b, size=(7, 7), mode='nearest')
            ch_b = out_b.shape[1]
            
            # Build Head
            # We project both to 256 channels for the attention block.
            self.head = FusionHead(ch_a, ch_b, 256, dropout_prob)
            self.head.classifier = nn.Linear(256, num_classes)
            
            # Initialize new params
            for m in [self.head]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            # Initialize classifier bias to zero
            nn.init.zeros_(self.head.classifier.bias)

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
        
        # 1. Features from Backbone A
        f_a = self.backbone_a(x)
        if f_a.dim() == 2:
            f_a = f_a.unsqueeze(-1).unsqueeze(-1)
        if f_a.shape[-1] != 7:
            f_a = torch.nn.functional.interpolate(f_a, size=(7, 7), mode='nearest')
            
        # 2. Features from Backbone B
        f_b = self.backbone_b(x)
        if f_b.dim() == 2:
            f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        if f_b.shape[-1] != 7:
            f_b = torch.nn.functional.interpolate(f_b, size=(7, 7), mode='nearest')
            
        # 3. Fusion
        fused = self.head(f_a, f_b)
        
        if is_probing: return fused
        return self.head.classifier(fused)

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