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

class _DenseBlock(nn.Module):
    def __init__(self, in_ch, growth_rate, bottleneck=False):
        super().__init__()
        if bottleneck:
            inter = 4 * growth_rate
            self.layers = nn.Sequential(
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, inter, 1, bias=False),
                nn.BatchNorm2d(inter),
                nn.ReLU(inplace=True),
                nn.Conv2d(inter, growth_rate, 3, padding=1, bias=False)
            )
        else:
            self.layers = nn.Sequential(
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, growth_rate, 3, padding=1, bias=False)
            )

    def forward(self, x):
        return self.layers(x)

class _DenseLayer(nn.Module):
    def __init__(self, in_ch, growth_rate, bottleneck=False):
        super().__init__()
        self.block = _DenseBlock(in_ch, growth_rate, bottleneck)

    def forward(self, x):
        new_feat = self.block(x)
        return torch.cat([x, new_feat], dim=1)

class _Transition(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.relu = nn.ReLU(inplace=True)
        self.avg_pool = nn.AvgPool2d(2, stride=2)
        self.conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        x = self.bn(x)
        x = self.relu(x)
        x = self.avg_pool(x)
        x = self.conv(x)
        return x

class _TVBackbone(nn.Module):
    def __init__(self, name, in_ch=3):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        
        # Remove the final classification layer to get features
        if hasattr(self.m, 'fc'):
            self.m.fc = nn.Identity()
        elif hasattr(self.m, 'classifier'):
            self.m.classifier = nn.Identity()
        elif hasattr(self.m, 'head'):
            self.m.head = nn.Identity()
            
        self.adapt = nn.Conv2d(in_ch, 3, 1) if in_ch != 3 else nn.Identity()
        self._dim = None

    def _probe_dim(self, x):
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

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))
        
        # 1. Pretrained Backbone (ResNet50 for strong global features, robust availability)
        self.backbone = _TVBackbone("resnet50", in_ch=3).to(device)
        self.dim_bb = self.backbone._probe_dim(torch.zeros(1, 3, 224, 224, device=device))
        
        # 2. Custom DenseNet Stream (for local texture, dense connections for gradient flow)
        # Input 256x256
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 7, 2, 3, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1)
        )
        # 128x128
        
        # Dense Block 1
        self.dense_block1 = nn.Sequential(
            _DenseLayer(48, 12, bottleneck=False),
            _DenseLayer(60, 12, bottleneck=False),
            _DenseLayer(72, 12, bottleneck=False),
            _DenseLayer(84, 12, bottleneck=False),
            _DenseLayer(96, 12, bottleneck=False),
            _DenseLayer(108, 12, bottleneck=False),
            _DenseLayer(120, 12, bottleneck=False),
            _DenseLayer(132, 12, bottleneck=False),
        )
        # 48 + 8*12 = 144
        self.trans1 = _Transition(144, 72)
        # 64x64
        
        # Dense Block 2
        self.dense_block2 = nn.Sequential(
            _DenseLayer(72, 12, bottleneck=False),
            _DenseLayer(84, 12, bottleneck=False),
            _DenseLayer(96, 12, bottleneck=False),
            _DenseLayer(108, 12, bottleneck=False),
            _DenseLayer(120, 12, bottleneck=False),
            _DenseLayer(132, 12, bottleneck=False),
            _DenseLayer(144, 12, bottleneck=False),
            _DenseLayer(156, 12, bottleneck=False),
        )
        # 72 + 8*12 = 168
        self.trans2 = _Transition(168, 84)
        # 32x32
        
        # Dense Block 3
        self.dense_block3 = nn.Sequential(
            _DenseLayer(84, 12, bottleneck=False),
            _DenseLayer(96, 12, bottleneck=False),
            _DenseLayer(108, 12, bottleneck=False),
            _DenseLayer(120, 12, bottleneck=False),
            _DenseLayer(132, 12, bottleneck=False),
            _DenseLayer(144, 12, bottleneck=False),
            _DenseLayer(156, 12, bottleneck=False),
            _DenseLayer(168, 12, bottleneck=False),
        )
        # 84 + 8*12 = 180
        self.trans3 = _Transition(180, 90)
        # 16x16
        
        # Dense Block 4
        self.dense_block4 = nn.Sequential(
            _DenseLayer(90, 12, bottleneck=False),
            _DenseLayer(102, 12, bottleneck=False),
            _DenseLayer(114, 12, bottleneck=False),
            _DenseLayer(126, 12, bottleneck=False),
            _DenseLayer(138, 12, bottleneck=False),
            _DenseLayer(150, 12, bottleneck=False),
            _DenseLayer(162, 12, bottleneck=False),
            _DenseLayer(174, 12, bottleneck=False),
        )
        # 90 + 8*12 = 186
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # 3. Fusion
        fused_dim = self.dim_bb + 186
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
        
        # Dense stream
        r = self.stem(x)
        r = self.dense_block1(r)
        r = self.trans1(r)
        r = self.dense_block2(r)
        r = self.trans2(r)
        r = self.dense_block3(r)
        r = self.trans3(r)
        r = self.dense_block4(r)
        r = self.pool(r).flatten(1)
        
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