import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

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
# Gated Spatial Fusion with Multi-Pooling
# -------------------------------------------------
class GatedSpatialFusion(nn.Module):
    """
    Takes spatial feature maps from two backbones (possibly different sizes),
    aligns them to a common size, computes a learned spatial gate,
    fuses via gated combination, then applies multi-pooling (avg + max).
    """
    def __init__(self, ch_a, ch_b, target_size=14):
        super().__init__()
        self.target_size = target_size
        
        # Project each backbone's channels to a common dimension
        common_ch = 256
        self.proj_a = nn.Sequential(
            nn.Conv2d(ch_a, common_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(common_ch),
            nn.GELU()
        )
        self.proj_b = nn.Sequential(
            nn.Conv2d(ch_b, common_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(common_ch),
            nn.GELU()
        )
        
        # Spatial gating: learn a per-pixel weight from both feature maps
        # gate_net takes 2*common_ch input (concatenated a and b)
        self.gate_net = nn.Sequential(
            nn.Conv2d(common_ch * 2, common_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(common_ch),
            nn.GELU(),
            nn.Conv2d(common_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        # Per-pixel transformation: takes concatenated [a, b] (2*common_ch) -> common_ch
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(common_ch * 2, common_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(common_ch),
            nn.GELU(),
            nn.Conv2d(common_ch, common_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(common_ch),
            nn.GELU()
        )
        
        # Multi-pooling
        self.gm_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        # Learnable generalized mean exponent
        self.gm_p = nn.Parameter(torch.tensor(1.0))
        
        # Classifier head on fused features
        self.classifier_proj = nn.Sequential(
            nn.Linear(common_ch * 3, common_ch),
            nn.GELU(),
            nn.Linear(common_ch, common_ch)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _gm_pool(self, x):
        """Generalized mean pooling with learnable p"""
        p = torch.clamp(self.gm_p, 0.1, 3.0)
        # x: (B, C, H, W)
        abs_x = x.abs() + 1e-8
        gm = (abs_x.pow(p).mean(dim=[2, 3])).pow(1.0 / p)
        sign = x.mean(dim=[2, 3]).sign()
        return gm * sign
    
    def forward(self, feat_a, feat_b):
        # Align to target size
        if feat_a.shape[-2:] != (self.target_size, self.target_size):
            feat_a = F.interpolate(feat_a, size=(self.target_size, self.target_size), mode='bilinear', align_corners=False)
        if feat_b.shape[-2:] != (self.target_size, self.target_size):
            feat_b = F.interpolate(feat_b, size=(self.target_size, self.target_size), mode='bilinear', align_corners=False)
        
        # Project to common channels
        a = self.proj_a(feat_a)  # (B, 256, 14, 14)
        b = self.proj_b(feat_b)  # (B, 256, 14, 14)
        
        # Compute spatial gate from concatenated features (512 channels)
        gate_input = torch.cat([a, b], dim=1)  # (B, 512, 14, 14)
        gate = self.gate_net(gate_input)  # (B, 1, 14, 14)
        
        # Gated fusion: gate selects between a and b at each pixel
        gated = gate * a + (1 - gate) * b  # (B, 256, 14, 14)
        
        # Transform: take concatenated [a, b] (512ch) -> 256ch
        fused_spatial = self.fuse_conv(gate_input)  # (B, 256, 14, 14)
        
        # Combine gated and transformed
        fused_spatial = fused_spatial + gated  # (B, 256, 14, 14)
        
        # Multi-pooling
        avg_pool = self.gm_pool(fused_spatial).flatten(1)  # (B, 256)
        max_pool = self.max_pool(fused_spatial).flatten(1)  # (B, 256)
        gm_pool = self._gm_pool(fused_spatial)  # (B, 256)
        
        # Concatenate all pooling results
        fused = torch.cat([avg_pool, max_pool, gm_pool], dim=1)  # (B, 768)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "GatedSpatialMultiPool"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Backbones: truncate=2 to get spatial feature maps
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            ch_a = feat_a.shape[1]  # 1536
            ch_b = feat_b.shape[1]  # 320
        
        # Create fusion module
        self.fusion = GatedSpatialFusion(ch_a, ch_b, target_size=14).to(self.device)
        
        # Classifier: input dim is 256*3 = 768
        dim_fused = 768
        self.classifier = nn.Linear(dim_fused, num_classes).to(self.device)
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)
        
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        feat_a = self.backbone_a(x)  # (B, 1536, H_a, W_a)
        feat_b = self.backbone_b(x)  # (B, 320, H_b, W_b)
        
        fused = self.fusion(feat_a, feat_b)  # (B, 768)
        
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