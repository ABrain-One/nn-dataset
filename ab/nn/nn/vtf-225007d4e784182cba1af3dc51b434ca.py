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
    def __init__(self, name, truncate=1, in_ch=3):
        super().__init__()
        # Use a robust, widely available backbone: ResNet50
        # RegNetY_160mf is not in all torchvision versions. ResNet50 is stable.
        if hasattr(torchvision.models, "get_model"):
            try:
                self.m = torchvision.models.get_model(name, weights="DEFAULT")
            except (ValueError, KeyError):
                # Fallback to ResNet50 if specific model not found
                self.m = torchvision.models.get_model("resnet50", weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        
        if truncate:
            children = list(self.m.children())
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
    def __init__(self, c, reduction=8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Linear(c, c // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c // reduction, c, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        s = self.squeeze(x).view(b, c)
        s = self.excite(s).view(b, c, 1, 1)
        return x * s

class _BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)
        
        self.use_se = use_se
        if use_se:
            self.se = _SEBlock(out_c)
        
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        identity = x
        if self.downsample:
            identity = self.downsample(x)
        
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.use_se:
            out = self.se(out)
            
        out += identity
        return self.act(out)

class _ResStage(nn.Module):
    def __init__(self, in_c, out_c, num_blocks, stride, use_se=False):
        super().__init__()
        self.blocks = nn.ModuleList([
            _BasicBlock(in_c if i == 0 else out_c, out_c, stride if i == 0 else 1, use_se)
            for i in range(num_blocks)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))
        
        # 1. Pretrained Backbone (ResNet50 for strong global features, robust availability)
        self.backbone = _TVBackbone("resnet50", truncate=1).to(device)
        self.dim_bb = self.backbone._probe_dim(torch.zeros(1, 3, 224, 224, device=device))
        
        # 2. Custom Residual CNN Stream (for local texture, SE blocks for channel attention)
        # Input 256x256
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True)
        )
        # 128x128
        self.stage1 = _ResStage(64, 64, 2, 1, use_se=False)
        # 64x64
        self.stage2 = _ResStage(64, 128, 3, 2, use_se=True)
        # 32x32
        self.stage3 = _ResStage(128, 256, 3, 2, use_se=True)
        # 16x16
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # 3. Fusion
        fused_dim = self.dim_bb + 256
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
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