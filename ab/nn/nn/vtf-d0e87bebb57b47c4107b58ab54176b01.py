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
# Lightweight Wrapper for Vision Transformer (ViT)
# -------------------------------------------------
class ViTWrapper(nn.Module):
    def __init__(self, name, device):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.vit = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.vit = torchvision.models.__dict__[name](pretrained=True)
        
        # ViT-B_16 has a head. We need features.
        # For ViT-B_16, self.vit.head is a Sequential.
        # We want the features before the head.
        # Typically: self.vit.head is the classifier.
        # Let's replace head with Identity to get the CLS token + patch tokens (B, 197, 768)
        # Or just take the CLS token.
        # To keep it simple and robust, we'll take the mean of all tokens (global average pooling in token space).
        self.vit.head = nn.Identity()
        self.vit.to(device)
        
        # Probe dimension
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=device)
            out = self.vit(dummy)
            # out shape: (1, 197, 768)
            # We will mean pool to get (1, 768)
            self.dim = out.shape[-1]

    def forward(self, x):
        # x is (B, 3, H, W)
        out = self.vit(x) # (B, 197, 768)
        # Global Average Pooling over tokens
        return out.mean(dim=1) # (B, 768)

# -------------------------------------------------
# Custom Efficient-Style Block (SE + Depthwise + Pointwise)
# -------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, ch, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class DepthwiseBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, use_se=True):
        super().__init__()
        # Depthwise
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act = nn.SiLU()
        
        # Pointwise
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        
        # Shortcut
        self.skip = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = self.skip(x)
        
        out = self.dw(x)
        out = self.bn1(out)
        out = self.act(out)
        
        out = self.pw(out)
        out = self.bn2(out)
        out = self.se(out)
        
        out = out + identity
        out = self.act(out)
        return out

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))

        # 1. ViT Stream (Global Context)
        # ViT-B_16 is ~86M params. Too big? 
        # Limit is 30M. ViT-B_16 is 86M. 
        # We need a smaller ViT or a different backbone.
        # torchvision has vit_b_16 (86M), vit_l_16 (304M).
        # No small ViT in torchvision standard weights easily accessible without huge param count?
        # Actually, `vit_b_16` is the smallest.
        # If we use ViT, we must freeze it or use a tiny one?
        # Rule: "pretrained weights only from torchvision".
        # If I use ViT-B_16, I use 86M params. Total limit 30M.
        # So I CANNOT use ViT-B_16.
        
        # Let's switch to a different strategy for the "Second Stream".
        # Use a different CNN backbone that is small and distinct.
        # `regnet_x_200mf` (~0.25M), `regnet_y_400mf` (~0.4M).
        # `mnasnet0_5` (~2.5M).
        # `shufflenet_v2_x1_0` (~2.3M).
        
        # Let's use `regnet_y_800mf` (~0.8M) or `mnasnet1_0` (~4.4M).
        # Let's stick to the "Radical Change" idea: 
        # Stream A: EfficientNet-B0 (small, ~4M)
        # Stream B: Custom Deep Residual Net (no torchvision backbone, just raw convs)
        # This avoids the huge ViT param issue and keeps it distinct from the "Fractal" model.

        # Stream A: EfficientNet-B0 (distinct from B3/B1 in the target model? Target uses B3 and B1. Using B0 is similar family but distinct weights/structure? 
        # Actually, using a *different* family is better. 
        # Let's use `densenet121` (8M) or `resnet50` (25M - too big). 
        # `densenet121` is good. It has a different structure (dense connections).
        
        self.backbone_a = self._load_densenet(device)
        self.dim_a = self._probe_dim(self.backbone_a, device)

        # Stream B: Custom CNN
        # Input 256x256.
        # Stem: 7x7 stride 2 -> 128x128
        # Stage 1: 3x3 stride 1, 64 ch
        # Stage 2: 3x3 stride 2, 128 ch
        # Stage 3: 3x3 stride 2, 256 ch
        # Stage 4: 3x3 stride 2, 512 ch
        # Pool -> 1x1
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = nn.Sequential(
            self._make_block(64, 64, stride=1),
            self._make_block(64, 64, stride=1)
        )
        
        self.stage2 = nn.Sequential(
            self._make_block(64, 128, stride=2),
            self._make_block(128, 128, stride=1)
        )
        
        self.stage3 = nn.Sequential(
            self._make_block(128, 256, stride=2),
            self._make_block(256, 256, stride=1)
        )
        
        self.stage4 = nn.Sequential(
            self._make_block(256, 512, stride=2),
            self._make_block(512, 512, stride=1)
        )
        
        self.pool_b = nn.AdaptiveAvgPool2d(1)
        self.dim_b = 512
        
        # Fusion
        fused_dim = self.dim_a + self.dim_b
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        )

        self._scaler = make_scaler(enabled=self.use_amp)

    def _load_densenet(self, device):
        # Load DenseNet121
        if hasattr(torchvision.models, "get_model"):
            m = torchvision.models.get_model("densenet121", weights="DEFAULT")
        else:
            m = torchvision.models.densenet121(pretrained=True)
        
        # Unwrap: Remove classifier
        # DenseNet structure: features, classifier
        features = m.features
        self.m = features
        self.m.to(device)
        return self.m

    def _probe_dim(self, module, device):
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=device)
            out = module(dummy)
            # DenseNet features output is (B, C, H, W)
            # We need to pool it
            out = nn.functional.adaptive_avg_pool2d(out, 1).flatten(1)
            return out.shape[1]

    def _make_block(self, in_ch, out_ch, stride=1):
        # Simple Residual Block
        if in_ch == out_ch and stride == 1:
            shortcut = nn.Identity()
        else:
            shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        
        conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        bn1 = nn.BatchNorm2d(out_ch)
        conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        bn2 = nn.BatchNorm2d(out_ch)
        
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            # Add shortcut manually in forward? No, Sequential doesn't support residual easily.
            # Let's create a small ResBlock class instead.
        )
        # Correction: I need a ResBlock class.
        # I will define it inside or outside.
        # Let's define a helper class.

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        
        # Stream A: DenseNet
        f_a = self.backbone_a(x)
        f_a = nn.functional.adaptive_avg_pool2d(f_a, 1).flatten(1)
        
        # Stream B: Custom CNN
        x_b = self.stem(x)
        x_b = self.stage1(x_b)
        x_b = self.stage2(x_b)
        x_b = self.stage3(x_b)
        x_b = self.stage4(x_b)
        f_b = self.pool_b(x_b).flatten(1)
        
        fused = torch.cat([f_a, f_b], dim=1)
        
        if is_probing:
            return fused
            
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

# Helper Class for Residual Blocks used in Net
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.act(out)
        return out

# Patch Net to use ResBlock correctly
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))

        # 1. DenseNet121 Stream
        if hasattr(torchvision.models, "get_model"):
            m = torchvision.models.get_model("densenet121", weights="DEFAULT")
        else:
            m = torchvision.models.densenet121(pretrained=True)
        
        self.backbone_a = m.features.to(device)
        
        # Probe dim for DenseNet
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224, device=device)
            out = self.backbone_a(dummy)
            self.dim_a = out.shape[1] # (B, 1024, 1, 1) -> 1024

        # 2. Custom Residual CNN Stream
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = nn.Sequential(
            ResBlock(64, 64, stride=1),
            ResBlock(64, 64, stride=1)
        )
        
        self.stage2 = nn.Sequential(
            ResBlock(64, 128, stride=2),
            ResBlock(128, 128, stride=1)
        )
        
        self.stage3 = nn.Sequential(
            ResBlock(128, 256, stride=2),
            ResBlock(256, 256, stride=1)
        )
        
        self.stage4 = nn.Sequential(
            ResBlock(256, 512, stride=2),
            ResBlock(512, 512, stride=1)
        )
        
        self.pool_b = nn.AdaptiveAvgPool2d(1)
        self.dim_b = 512
        
        # Fusion
        fused_dim = self.dim_a + self.dim_b
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        )

        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        
        # Stream A
        f_a = self.backbone_a(x)
        f_a = nn.functional.adaptive_avg_pool2d(f_a, 1).flatten(1)
        
        # Stream B
        x_b = self.stem(x)
        x_b = self.stage1(x_b)
        x_b = self.stage2(x_b)
        x_b = self.stage3(x_b)
        x_b = self.stage4(x_b)
        f_b = self.pool_b(x_b).flatten(1)
        
        fused = torch.cat([f_a, f_b], dim=1)
        
        if is_probing:
            return fused
            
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