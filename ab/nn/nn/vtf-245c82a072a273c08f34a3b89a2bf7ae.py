import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Helper: Flatten features
# -------------------------------------------------
def flatten_feats(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# Backbone Wrapper (Radical: No Fractal, just clean wrapper)
# -------------------------------------------------
class TVBackbone(nn.Module):
    def __init__(self, name, truncate=1, in_channels=3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        
        if truncate:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            if hasattr(self.m, 'head'):
                self.m.head = nn.Identity()
            elif hasattr(self.m, 'classifier'):
                self.m.classifier = nn.Identity()

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

# -------------------------------------------------
# Custom Block: DenseNet-style with SE (Radical: No Fractal)
# -------------------------------------------------
class _SE(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.GELU(),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = nn.functional.adaptive_avg_pool2d(x, 1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class _DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, dropout_prob=0.0):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.GELU()
        self.conv = nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(growth_rate)
        self.act2 = nn.GELU()
        self.se = _SE(growth_rate, reduction=4)
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        y = self.act(self.bn(x))
        y = self.conv(y)
        y = self.act2(self.bn2(y))
        y = self.se(y)
        y = self.drop(y)
        return y

class _DenseUnit(nn.Module):
    def __init__(self, in_channels, out_channels, num_layers, growth_rate, dropout_prob):
        super().__init__()
        self.blocks = nn.ModuleList()
        current_ch = in_channels
        for _ in range(num_layers):
            self.blocks.append(_DenseBlock(current_ch, growth_rate, dropout_prob))
            current_ch += growth_rate
        self.final_ch = current_ch
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Transition layer to match out_channels if needed
        self.transition = nn.Identity()
        if current_ch != out_channels:
            self.transition = nn.Sequential(
                nn.Conv2d(current_ch, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        for blk in self.blocks:
            x = torch.cat([x, blk(x)], dim=1)
        x = self.transition(x)
        return self.pool(x)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # 1. Strong Pretrained Backbone (EfficientNet B2 for a balance of speed/accuracy)
        self.backbone = TVBackbone("efficientnet_b2", truncate=1, in_channels=3).to(device)
        
        # 2. Custom Dense Stream (Radical: DenseNet-style, no fractal)
        # Input is 256x256.
        # Stem: 3->48, 256->128
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU()
        ).to(device)
        
        # Stage 1: 128x128, 48->96 (growth 12, 4 layers -> 48+48=96)
        self.stage1 = _DenseUnit(48, 96, num_layers=4, growth_rate=12, dropout_prob=dropout_prob).to(device)
        
        # Stage 2: 64x64, 96->192 (growth 24, 4 layers -> 96+96=192)
        self.stage2 = _DenseUnit(96, 192, num_layers=4, growth_rate=24, dropout_prob=dropout_prob).to(device)
        
        # Stage 3: 32x32, 192->384 (growth 48, 4 layers -> 192+192=384)
        self.stage3 = _DenseUnit(192, 384, num_layers=4, growth_rate=48, dropout_prob=dropout_prob).to(device)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout_prob)

        # 3. Fusion Classifier
        # Probe backbone dim
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            feat_bb = flatten_feats(self.backbone(dummy))
            dim_bb = feat_bb.shape[1]
            
            # Probe dense stream dim (should be 384)
            dummy_in = torch.zeros(1, 3, 256, 256, device=device)
            feat_ds = self.stem(dummy_in)
            feat_ds = self.stage1(feat_ds)
            feat_ds = self.stage2(feat_ds)
            feat_ds = self.stage3(feat_ds)
            feat_ds = flatten_feats(feat_ds)
            dim_ds = feat_ds.shape[1]
        self.train()

        fused_dim = dim_bb + dim_ds
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        ).to(device)
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)

        # Backbone stream
        f_bb = flatten_feats(self.backbone(x))
        
        # Dense stream
        f_ds = self.stem(x)
        f_ds = self.stage1(f_ds)
        f_ds = self.stage2(f_ds)
        f_ds = self.stage3(f_ds)
        f_ds = flatten_feats(f_ds)
        f_ds = self.drop(f_ds)
        
        fused = torch.cat([f_bb, f_ds], dim=1)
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