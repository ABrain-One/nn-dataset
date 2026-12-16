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

class _TV(nn.Module):
    def __init__(self, name, truncate=1, in_ch=3):
        super().__init__()
        self.adapt = nn.Conv2d(in_ch, 3, 1) if in_ch != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        if truncate:
            children = list(self.m.children())
            self.m = nn.Sequential(*children[:-truncate])
        self._dim = None

    def probe(self, x):
        if self._dim is None:
            with torch.no_grad():
                d = torch.zeros(1, 3, 224, 224, device=x.device)
                o = self.m(self.adapt(d))
                if o.dim() == 4:
                    o = nn.functional.adaptive_avg_pool2d(o, 1).flatten(1)
                elif o.dim() == 3:
                    o = o.mean(1)
                self._dim = o.shape[1]
        return self._dim

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(-1).unsqueeze(-1)
        x = self.adapt(x)
        y = self.m(x)
        if y.dim() == 4: return nn.functional.adaptive_avg_pool2d(y, 1).flatten(1)
        if y.dim() == 3: return y.mean(1)
        return y

class _SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Linear(c, max(c // r, 4))
        self.fc2 = nn.Linear(max(c // r, 4), c)
        self.act = nn.SiLU()

    def forward(self, x):
        b, c, _, _ = x.shape
        z = nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        z = self.act(self.fc1(z))
        z = self.fc2(z)
        z = torch.sigmoid(z).view(b, c, 1, 1)
        return x * z

class _Block(nn.Module):
    def __init__(self, c_in, c_out, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)
        self.se = _SE(c_out) if use_se else nn.Identity()
        self.skip = nn.Identity()
        if c_in != c_out or stride != 1:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.se(y)
        return self.act(y + self.skip(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained Backbone (ResNet50)
        self.backbone = _TV("resnet50", truncate=1).to(device)
        self.dim_bb = self.backbone.probe(torch.zeros(1, 3, 224, 224, device=device))

        # 2. Custom SE-Residual Stream
        # Input 256x256
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, 2, 3, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        # 128x128
        self.stage1 = nn.Sequential(
            _Block(32, 32),
            _Block(32, 32)
        )
        # 64x64
        self.stage2 = nn.Sequential(
            _Block(32, 64, stride=2, use_se=True),
            _Block(64, 64, use_se=True)
        )
        # 32x32
        self.stage3 = nn.Sequential(
            _Block(64, 128, stride=2, use_se=True),
            _Block(128, 128, use_se=True)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)

        # 3. Fusion Classifier
        fused_dim = self.dim_bb + 128
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(256, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # Backbone stream
        f_bb = self.backbone(x)
        
        # Residual stream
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