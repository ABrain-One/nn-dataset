import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

class _TVBackbone(nn.Module):
    def __init__(self, model_name, truncate=1):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model_name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[model_name](pretrained=True)
        
        if truncate:
            children = list(self.m.children())
            self.m = nn.Sequential(*children[:-truncate])
        self._dim = None

    def probe_dim(self, device):
        if self._dim is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=device)
                out = self.m(dummy)
                if out.dim() == 4:
                    out = nn.functional.adaptive_avg_pool2d(out, 1).flatten(1)
                elif out.dim() == 3:
                    out = out.mean(1)
                self._dim = out.shape[1]
        return self._dim

    def forward(self, x):
        x = self.m(x)
        if x.dim() == 4:
            return nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        if x.dim() == 3:
            return x.mean(1)
        return x

class _SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)
        self.act = nn.SiLU()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = nn.functional.adaptive_avg_pool2d(x, 1).view(b, c)
        y = self.act(self.fc1(y))
        y = self.fc2(y)
        y = torch.sigmoid(y).view(b, c, 1, 1)
        return x * y

class _ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()
        self.se = _SEBlock(out_ch) if use_se else nn.Identity()
        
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
        out = self.se(out)
        out += identity
        return self.act(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained Backbone (EfficientNet-B0) for global, semantic features
        # EfficientNet-B0 is a strong, efficient backbone.
        self.backbone = _TVBackbone("efficientnet_b0", truncate=1).to(device)
        self.dim_bb = self.backbone.probe_dim(device)

        # 2. Custom CNN Stream (ResNet-style with SE) for local, fine-grained texture features
        # Input is 256x256.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 7, 2, 3, bias=False),  # 256 -> 128
            nn.BatchNorm2d(48),
            nn.SiLU()
        )
        
        # Stage 1: 128x128, 48 channels
        self.stage1 = nn.Sequential(
            _ResBlock(48, 48, stride=1, use_se=False),
            _ResBlock(48, 48, stride=1, use_se=False)
        )
        
        # Stage 2: 64x64, 96 channels
        self.stage2 = nn.Sequential(
            _ResBlock(48, 96, stride=2, use_se=True),
            _ResBlock(96, 96, stride=1, use_se=True)
        )
        
        # Stage 3: 32x32, 192 channels
        self.stage3 = nn.Sequential(
            _ResBlock(96, 192, stride=2, use_se=True),
            _ResBlock(192, 192, stride=1, use_se=True)
        )
        
        # Pool to 1x1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)

        # 3. Fusion Classifier
        fused_dim = self.dim_bb + 192
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
        )

        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # Stream 1: Pretrained Backbone
        f_bb = self.backbone(x)
        
        # Stream 2: Custom Residual CNN
        r = self.stem(x)
        r = self.stage1(r)
        r = self.stage2(r)
        r = self.stage3(r)
        r = self.pool(r).flatten(1)
        r = self.drop(r)
        
        # Fusion
        fused = torch.cat([f_bb, r], dim=1)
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