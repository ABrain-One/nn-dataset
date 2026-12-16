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

class _TVFeature(nn.Module):
    def __init__(self, name, truncate=1):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        if truncate:
            children = list(self.m.children())
            self.m = nn.Sequential(*children[:-truncate])
        self.adapt = nn.Identity()
        self._dim = None

    def probe(self, x):
        if self._dim is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=x.device)
                out = self.m(self.adapt(dummy))
                if out.dim() == 4:
                    out = nn.functional.adaptive_avg_pool2d(out, 1).flatten(1)
                elif out.dim() == 3:
                    out = out.mean(1)
                self._dim = out.shape[1]
        return self._dim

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

class _SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, max(c // r, 4)),
            nn.SiLU(),
            nn.Linear(max(c // r, 4), c),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        s = nn.functional.adaptive_avg_pool2d(x, 1).view(b, c)
        s = self.fc(s).view(b, c, 1, 1)
        return x * s

class _Block(nn.Module):
    def __init__(self, in_c, out_c, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()
        self.se = _SE(out_c) if use_se else nn.Identity()
        self.skip = nn.Identity()
        if in_c != out_c or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.se(y)
        y += self.skip(x)
        return self.act(y)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained Backbone (ResNet50)
        self.backbone = _TVFeature("resnet50", truncate=1).to(device)
        self.dim_bb = self.backbone.probe(torch.zeros(1, 3, 224, 224, device=device))

        # 2. Custom CNN Stream (ResNet-style with SE)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 7, 2, 3, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU()
        )
        # 128x128
        self.stage1 = nn.Sequential(
            _Block(48, 48, 1, False),
            _Block(48, 48, 1, False)
        )
        # 64x64
        self.stage2 = nn.Sequential(
            _Block(48, 96, 2, True),
            _Block(96, 96, 1, True)
        )
        # 32x32
        self.stage3 = nn.Sequential(
            _Block(96, 192, 2, True),
            _Block(192, 192, 1, True)
        )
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

        f_bb = self.backbone(x)

        r = self.stem(x)
        r = self.stage1(r)
        r = self.stage2(r)
        r = self.stage3(r)
        r = self.pool(r).flatten(1)
        r = self.drop(r)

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