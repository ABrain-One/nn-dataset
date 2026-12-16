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
# DONOR A IDEA: ResNet-style Bottleneck with Identity Skip Connections
# -------------------------------------------------
class ResNetBottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, dropout_prob=0.0):
        super().__init__()
        mid_channels = out_channels // self.expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        
        # Robust Downsample logic:
        # If dimensions change (stride > 1) or channels change, we need a projection.
        if downsample is not None:
            self.downsample = downsample
        elif stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        if self.downsample is not None:
            identity = self.downsample(x)
        else:
            # Safety check: if shapes still don't match (shouldn't happen with proper init), interpolate
            if out.shape != identity.shape:
                identity = torch.nn.functional.interpolate(identity, size=out.shape[2:], mode='bilinear', align_corners=False)
                if out.shape[1] != identity.shape[1]:
                    # This case should be handled by downsample, but if not, we can't easily fix without params.
                    # However, our initialization logic above ensures downsample is created if needed.
                    pass 

        out += identity
        out = self.act(out)
        out = self.dropout(out)
        return out

# -------------------------------------------------
# DONOR B IDEA: Inception-Style Multi-Scale Block (GoogLeNet style)
# -------------------------------------------------
class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_prob=0.0):
        super().__init__()
        # Branch 1: 1x1 Conv
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        # Branch 2: 3x3 Conv
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        # Branch 3: 5x5 Conv (reduced to save compute, or keep if small)
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 8, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 8),
            nn.Conv2d(out_channels // 8, out_channels // 4, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        # Branch 4: MaxPool + 1x1 Conv
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1, ceil_mode=True),
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.GELU()
        )
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out4 = self.branch4(x)
        # Concatenate branches
        out = torch.cat([out1, out2, out3, out4], dim=1)
        out = self.dropout(out)
        return out

# -------------------------------------------------
# Net (Hybrid Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Inception_Res_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone A: EfficientNet B3 (Strong baseline) ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # --- Backbone B: MobileNetV2 (Lightweight, different receptive field) ---
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # --- Stream 1: Inception + ResNet Bottleneck (Idea from DONOR A and DONOR B) ---
        # Apply Inception block to the output of Backbone B to capture multi-scale features
        # Then apply ResNet Bottleneck for hierarchical refinement
        
        # MobileNetV2 outputs 1280 channels
        curr_ch = 1280
        self.inception_stream = nn.Sequential()
        self.inception_stream.add_module("inception1", InceptionBlock(curr_ch, 256, dropout_prob))
        self.inception_stream.add_module("pool1", nn.MaxPool2d(kernel_size=2, stride=2))
        
        # ResNet Bottleneck on the output of Inception
        # Input to ResNet: 256 channels. 
        # We want to end up with a feature vector that can be fused.
        # Let's use a ResNet block that maintains channel count or expands it.
        # If we use stride 1, spatial size is preserved.
        self.res_stream = nn.Sequential()
        self.res_stream.add_module("res1", ResNetBottleneck(256, 256, stride=1, dropout_prob=dropout_prob))
        self.res_stream.add_module("res2", ResNetBottleneck(256, 512, stride=2, dropout_prob=dropout_prob))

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
        for m in self.inception_stream.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        for m in self.res_stream.modules():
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
        
        # 1. Backbone A (EfficientNet B3)
        f_a = adaptive_pool_flatten(self.backbone_a(x))

        # 2. Backbone B (MobileNetV2) -> Inception -> ResNet
        feat_b = self.backbone_b(x)
        if feat_b.dim() == 2:
            feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
        # Ensure spatial size is at least 2x2 for pooling in inception stream
        if feat_b.shape[-1] < 2:
            feat_b = torch.nn.functional.interpolate(feat_b, size=(2, 2), mode='nearest')
        
        f_b_inception = self.inception_stream(feat_b)
        f_b_res = self.res_stream(f_b_inception)
        f_b = adaptive_pool_flatten(f_b_res)

        fused = torch.cat([f_a, f_b], dim=1)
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