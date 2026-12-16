import torch
import torch.nn as nn
import torch.nn.functional as F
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

class _DWConv(nn.Module):
    def __init__(self, ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, k, s, p, groups=ch, bias=False)
        self.bn = nn.BatchNorm2d(ch)

    def forward(self, x):
        return self.bn(self.conv(x))

class _SE(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // r),
            nn.SiLU(),
            nn.Linear(ch // r, ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class _Block(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, use_se=True, use_dw=True):
        super().__init__()
        self.use_dw = use_dw
        self.use_se = use_se
        
        if use_dw:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.act1 = nn.SiLU()
            
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride, 1, groups=out_ch, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.act2 = nn.SiLU()
            
            self.conv3 = nn.Conv2d(out_ch, out_ch, 1, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(out_ch)
            
            self.se = _SE(out_ch) if use_se else nn.Identity()
            
            self.shortcut = nn.Identity()
            if stride != 1 or in_ch != out_ch:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                    nn.BatchNorm2d(out_ch)
                )
        else:
            # Standard residual
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.act1 = nn.SiLU()
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.se = _SE(out_ch) if use_se else nn.Identity()
            
            self.shortcut = nn.Identity()
            if stride != 1 or in_ch != out_ch:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                    nn.BatchNorm2d(out_ch)
                )

    def forward(self, x):
        if self.use_dw:
            y = self.act1(self.bn1(self.conv1(x)))
            y = self.act2(self.bn2(self.conv2(y)))
            y = self.bn3(self.conv3(y))
            y = self.se(y)
            return y + self.shortcut(x)
        else:
            y = self.act1(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y))
            y = self.se(y)
            return y + self.shortcut(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. MobileNetV3 Small Backbone (Radical change from ResNet/EfficientNet heavy blocks)
        # We build a custom MobileNetV3-like stream from scratch to avoid similarity to torchvision wrappers
        # Input: 256x256x3
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish()
        )
        
        # Stage 1: 128x128
        self.stage1 = nn.Sequential(
            _Block(16, 16, stride=1, use_se=False, use_dw=True),
            _Block(16, 24, stride=2, use_se=False, use_dw=True), # 64x64
            _Block(24, 24, stride=1, use_se=False, use_dw=True),
            _Block(24, 40, stride=2, use_se=False, use_dw=True), # 32x32
            _Block(40, 40, stride=1, use_se=True, use_dw=True),
            _Block(40, 40, stride=1, use_se=True, use_dw=True),
        )
        
        # Stage 2: 16x16
        self.stage2 = nn.Sequential(
            _Block(40, 80, stride=2, use_se=False, use_dw=True), # 16x16
            _Block(80, 80, stride=1, use_se=True, use_dw=True),
            _Block(80, 80, stride=1, use_se=True, use_dw=True),
            _Block(80, 112, stride=1, use_se=True, use_dw=True),
            _Block(112, 112, stride=1, use_se=True, use_dw=True),
            _Block(112, 112, stride=1, use_se=True, use_dw=True),
        )
        
        # Head: 16x16 -> Global Avg Pool
        self.head_conv = nn.Conv2d(112, 576, 1, 1, bias=False)
        self.head_bn = nn.BatchNorm2d(576)
        self.head_act = nn.Hardswish()
        self.head_se = _SE(576, r=12)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(576, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x.to(self.device)
        
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        
        x = self.head_act(self.head_bn(self.head_conv(x)))
        x = self.head_se(x)
        
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        
        return self.classifier(x)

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