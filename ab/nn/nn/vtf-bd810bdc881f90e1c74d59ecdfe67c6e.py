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

class _TV(nn.Module):
    def __init__(self, name, in_ch=3, truncate=1):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        
        if truncate:
            children = list(self.m.children())
            self.m = nn.Sequential(*children[:-truncate])
            
        self.adapter = nn.Conv2d(in_ch, 3, 1) if in_ch != 3 else nn.Identity()

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        x = self.adapter(x)
        y = self.m(x)
        if y.dim() == 4:
            return nn.functional.adaptive_avg_pool2d(y, 1).flatten(1)
        if y.dim() == 3:
            return y.mean(1)
        return y

class _SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        scale = x.mean(dim=[2, 3])
        scale = self.sigmoid(self.fc2(self.relu(self.fc1(scale))))
        return x * scale.unsqueeze(-1).unsqueeze(-1)

class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.se = _SEBlock(out_channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)

class _ResStream(nn.Module):
    def __init__(self, in_channels, depth, channels, stride=1):
        super().__init__()
        self.blocks = nn.ModuleList()
        if stride != 1 or in_channels != channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels)
            )
            self.blocks.append(_BasicBlock(in_channels, channels, stride, downsample))
            in_channels = channels
        for _ in range(1, depth):
            self.blocks.append(_BasicBlock(in_channels, channels))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Backbone: ResNet18 (Pretrained)
        # ResNet18 has 11.7M params.
        self.backbone = _TV("resnet18", in_ch=3, truncate=1).to(device)
        # ResNet18 output dim is 512

        # 2. Custom Stream: SE-ResNet-like stream starting from 3 channels
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1)
        )
        # Stages
        # 256 -> 128 -> 64 -> 32 -> 16
        self.stage1 = _ResStream(64, 2, 64, stride=1)
        self.stage2 = _ResStream(64, 2, 128, stride=2)
        self.stage3 = _ResStream(128, 2, 256, stride=2)
        self.stage4 = _ResStream(256, 2, 512, stride=2)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)
        
        # 3. Fusion Classifier
        # Backbone dim: 512
        # Stream dim: 512
        fused_dim = 512 + 512
        
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
        )

        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # Backbone stream
        f_bb = self.backbone(x)
        
        # Custom stream
        s = self.stem(x)
        s = self.stage1(s)
        s = self.stage2(s)
        s = self.stage3(s)
        s = self.stage4(s)
        s = self.pool(s).flatten(1)
        s = self.drop(s)
        
        fused = torch.cat([f_bb, s], dim=1)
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