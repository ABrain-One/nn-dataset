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

def _flatten(x):
    if x.dim() == 4:
        return nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
    if x.dim() == 3:
        return x.mean(dim=1)
    return x.flatten(1)

class _TVBackbone(nn.Module):
    def __init__(self, name, truncate=1):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        if truncate:
            children = list(self.m.children())
            self.m = nn.Sequential(*children[:-truncate])

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        y = self.m(x)
        return _flatten(y)

class _DenseBlock(nn.Module):
    def __init__(self, in_ch, growth):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, 4 * growth, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth)
        self.conv2 = nn.Conv2d(4 * growth, growth, 3, 1, 1, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        y = self.act(self.bn1(x))
        y = self.conv1(y)
        y = self.act(self.bn2(y))
        y = self.conv2(y)
        return torch.cat([x, y], dim=1)

class _DenseStage(nn.Module):
    def __init__(self, in_ch, growth, blocks, reduction=0.5):
        super().__init__()
        self.dense = nn.ModuleList()
        cur = in_ch
        for _ in range(blocks):
            self.dense.append(_DenseBlock(cur, growth))
            cur += growth
        self.trans = nn.Sequential(
            nn.BatchNorm2d(cur),
            nn.Conv2d(cur, int(cur * reduction), 1, bias=False)
        )
        self.out_ch = int(cur * reduction)

    def forward(self, x):
        for blk in self.dense:
            x = blk(x)
        return self.trans(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained Backbone A (EfficientNet-B3)
        self.backbone_a = _TVBackbone("efficientnet_b3", truncate=1).to(device)
        self.dim_a = self._probe_dim(self.backbone_a, device)

        # 2. Pretrained Backbone B (RegNetY-400MF)
        self.backbone_b = _TVBackbone("regnet_y_400mf", truncate=1).to(device)
        self.dim_b = self._probe_dim(self.backbone_b, device)

        # 3. Custom Dense Stream (DenseNet-style)
        # Input: 256x256
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 7, 2, 3, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU()
        )
        # 128x128
        self.stage1 = _DenseStage(48, growth=16, blocks=2, reduction=1.0)
        # 64x64
        self.stage2 = _DenseStage(self.stage1.out_ch, growth=32, blocks=2, reduction=0.5)
        # 32x32
        self.stage3 = _DenseStage(self.stage2.out_ch, growth=64, blocks=2, reduction=0.5)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)
        self.dim_c = self.stage3.out_ch

        # 4. Fusion Classifier
        fused_dim = self.dim_a + self.dim_b + self.dim_c
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def _probe_dim(self, module, device):
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            out = module(dummy)
            return out.shape[1]

    def forward(self, x):
        x = x.to(self.device)
        
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)
        
        r = self.stem(x)
        r = self.stage1(r)
        r = self.stage2(r)
        r = self.stage3(r)
        r = self.pool(r).flatten(1)
        r = self.drop(r)
        
        fused = torch.cat([f_a, f_b, r], dim=1)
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