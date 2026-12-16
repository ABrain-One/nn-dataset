import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

class _TVBackbone(nn.Module):
    """
    Robust wrapper for torchvision backbones.
    Handles both old (pretrained=True) and new (weights=...) APIs.
    Truncates the head to return feature maps or pooled features.
    """
    def __init__(self, name, truncate=1, in_ch=3):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            try:
                self.m = torchvision.models.get_model(name, weights="DEFAULT")
            except (ValueError, KeyError):
                # Fallback to a robust model if specific one fails
                self.m = torchvision.models.get_model("resnet50", weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        
        if truncate:
            # EfficientNet and others have 'features' and 'classifier'
            # ResNet has 'conv1', 'bn1', ..., 'fc'
            # We take all children except the last one (the classifier)
            children = list(self.m.children())
            # If the last child is a classifier (Linear or Identity), remove it
            self.m = nn.Sequential(*children[:-truncate])
        
        self.adapt = nn.Conv2d(in_ch, 3, 1) if in_ch != 3 else nn.Identity()
        self._init_dim = None

    def _probe_dim(self, x):
        if self._init_dim is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=x.device)
                out = self.m(self.adapt(dummy))
                if out.dim() == 4:
                    out = nn.functional.adaptive_avg_pool2d(out, 1).flatten(1)
                elif out.dim() == 3:
                    out = out.mean(1)
                self._init_dim = out.shape[1]
        return self._init_dim

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        x = self.adapt(x)
        y = self.m(x)
        if y.dim() == 4:
            return nn.functional.adaptive_avg_pool2d(y, 1).flatten(1)
        if y.dim() == 3:
            return y.mean(1)
        return y

class _SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.SiLU(),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class _ResBlock(nn.Module):
    """
    Basic Residual Block with BatchNorm, SiLU, and optional SE attention.
    Uses 3x3 convolutions.
    """
    def __init__(self, in_ch, out_ch, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()
        
        self.use_se = use_se
        if use_se:
            self.se = _SEBlock(out_ch)
        
        self.shortcut = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.use_se:
            out = self.se(out)
            
        out += identity
        return self.act(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained Backbone (ResNet50) for global, semantic features
        # ResNet50 is robust, widely available, and strong on CIFAR after fine-tuning.
        self.backbone_res = _TVBackbone("resnet50", truncate=1).to(device)
        self.dim_res = self.backbone_res._probe_dim(torch.zeros(1, 3, 224, 224, device=device))

        # 2. Custom Residual CNN Stream for local, fine-grained texture features
        # This stream is lightweight and uses SE blocks to focus on important channels.
        # Input is 256x256.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, 2, 3, bias=False),  # 256 -> 128
            nn.BatchNorm2d(32),
            nn.SiLU()
        )
        
        # Stage 1: 128x128, 32 channels
        self.stage1 = nn.Sequential(
            _ResBlock(32, 32, stride=1, use_se=False),
            _ResBlock(32, 32, stride=1, use_se=False)
        )
        
        # Stage 2: 64x64, 64 channels
        self.stage2 = nn.Sequential(
            _ResBlock(32, 64, stride=2, use_se=True),
            _ResBlock(64, 64, stride=1, use_se=True)
        )
        
        # Stage 3: 32x32, 128 channels
        self.stage3 = nn.Sequential(
            _ResBlock(64, 128, stride=2, use_se=True),
            _ResBlock(128, 128, stride=1, use_se=True)
        )
        
        # Pool to 1x1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)

        # 3. Fusion Classifier
        # Concatenate ResNet50 features (2048) and Custom CNN features (128)
        fused_dim = self.dim_res + 128
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(256, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # Stream 1: Pretrained ResNet50
        f_res = self.backbone_res(x)
        
        # Stream 2: Custom Residual CNN
        r = self.stem(x)
        r = self.stage1(r)
        r = self.stage2(r)
        r = self.stage3(r)
        r = self.pool(r).flatten(1)
        r = self.drop(r)
        
        # Fusion
        fused = torch.cat([f_res, r], dim=1)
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