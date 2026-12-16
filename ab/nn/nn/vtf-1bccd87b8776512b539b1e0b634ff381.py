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

class _GELU(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return nn.functional.gelu(x)

class _EfficientNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, expansion=4, stride=1, drop_connect=0.2):
        super().__init__()
        self.drop_connect = drop_connect
        
        # 1x1 Expansion
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, in_ch * expansion, 1, bias=False),
            nn.BatchNorm2d(in_ch * expansion),
            _GELU()
        )
        
        # Depthwise Conv
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_ch * expansion, in_ch * expansion, kernel_size, stride, 
                      kernel_size // 2, groups=in_ch * expansion, bias=False),
            nn.BatchNorm2d(in_ch * expansion),
            _GELU()
        )
        
        # 1x1 Projection
        self.project = nn.Sequential(
            nn.Conv2d(in_ch * expansion, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        self.shortcut = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        y = self.expand(x)
        y = self.depthwise(y)
        y = self.project(y)
        
        if self.training and self.drop_connect > 0:
            # Stochastic Depth
            keep_prob = 1.0 - self.drop_connect
            mask = torch.bernoulli(torch.full((x.shape[0], 1, 1, 1), keep_prob, device=x.device))
            y = y * mask / keep_prob
        
        return x + y

class _Stem(nn.Module):
    def __init__(self, in_ch=3, out_ch=32):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = _GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained Vision Transformer (ViT-B/16)
        # ViT-B/16 has 86M params, but we truncate the head.
        # The backbone features are 768-dim.
        # We use the CLS token output from the final transformer block.
        
        # Load ViT-B/16
        # torchvision.models.vit_b_16 returns a model with a head.
        # We need to extract features before the head.
        # The structure is:
        # self.vit = ...
        # self.head = ...
        # We want self.vit output.
        
        try:
            vit = torchvision.models.vit_b_16(weights="DEFAULT")
        except Exception:
            vit = torchvision.models.vit_b_16(pretrained=True)
        
        # The ViT model in torchvision has a 'vit' attribute which is the transformer,
        # and a 'head' which is the classifier.
        # We take the transformer part.
        self.vit_backbone = vit.vit
        
        # ViT expects 224x224 input. We will resize/interpolate features if needed, 
        # but since training is fixed at 256x256, we need to handle the patch embedding.
        # ViT-B/16 uses 16x16 patches. 256/16 = 16 patches per side. 16*16 = 256 tokens.
        # The positional embeddings in pretrained ViT are for 14x14 (224/16).
        # We need to interpolate positional embeddings.
        
        # The vit_backbone has:
        # self.patch_embed = nn.Conv2d(3, 768, kernel_size=16, stride=16)
        # self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        # self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768)) # 1 + 14*14
        
        # We need to interpolate pos_embed for 256x256 input (257 tokens: 1 cls + 256 patches).
        
        # Get original pos_embed
        orig_pos_embed = self.vit_backbone.pos_embed.detach().clone()
        
        # New shape: 1, 257, 768
        # Original shape: 1, 197, 768
        # We need to interpolate the 196 patch embeddings to 256.
        
        cls_token = orig_pos_embed[:, :1, :]
        patch_pos_embed = orig_pos_embed[:, 1:, :]
        
        # patch_pos_embed is (1, 196, 768)
        # Reshape to (1, 14, 14, 768)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 1).reshape(1, 768, 14, 14)
        
        # Interpolate to (1, 768, 16, 16)
        patch_pos_embed = nn.functional.interpolate(patch_pos_embed, size=(16, 16), mode='bicubic', align_corners=False)
        
        # Reshape back to (1, 256, 768)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, 256, 768)
        
        # Concatenate cls_token
        new_pos_embed = torch.cat([cls_token, patch_pos_embed], dim=1)
        
        # Update pos_embed
        self.vit_backbone.pos_embed = nn.Parameter(new_pos_embed)
        
        # 2. Custom Lightweight CNN Branch (EfficientNet-style)
        # This branch processes the 256x256 image directly.
        self.cnn_stem = _Stem(3, 24)
        
        # EfficientNet-like blocks
        # Stage 1: 24 -> 24, 32x32
        self.cnn_stage1 = nn.Sequential(
            _EfficientNetBlock(24, 24, kernel_size=3, expansion=4, stride=1),
            _EfficientNetBlock(24, 24, kernel_size=3, expansion=4, stride=1),
        )
        
        # Stage 2: 24 -> 48, 16x16
        self.cnn_stage2 = nn.Sequential(
            _EfficientNetBlock(24, 48, kernel_size=5, expansion=4, stride=2),
            _EfficientNetBlock(48, 48, kernel_size=5, expansion=4, stride=1),
        )
        
        # Stage 3: 48 -> 96, 8x8
        self.cnn_stage3 = nn.Sequential(
            _EfficientNetBlock(48, 96, kernel_size=5, expansion=4, stride=2),
            _EfficientNetBlock(96, 96, kernel_size=5, expansion=4, stride=1),
        )
        
        # Global Pooling for CNN
        self.cnn_pool = nn.AdaptiveAvgPool2d(1)
        
        # 3. Fusion and Classification
        # ViT feature dim: 768
        # CNN feature dim: 96
        fused_dim = 768 + 96
        
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            _GELU(),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        
        # Freeze ViT initially? No, we fine-tune.
        # But to save memory/params, we might want to be careful.
        # ViT-B/16 has ~86M params. Total limit is 30M.
        # Wait. 86M > 30M.
        # I cannot use ViT-B/16.
        
        # I must use a smaller ViT or a different backbone.
        # ViT-B/16 is too big.
        # What about ResNet-50? 25M.
        # What about ConvNeXt-T? 28M.
        # What about EfficientNet-B0? 5M.
        
        # Let's switch to EfficientNet-B0 (5M params) + Custom CNN.
        # EfficientNet-B0 is a good strong model.
        
        # Re-initialize with EfficientNet-B0
        # We need to reset the module.
        
        # I will rewrite the __init__ to use EfficientNet-B0.

    def _reset_with_efficientnet(self, out_shape, prm, device):
        # This is a helper to re-init, but we can't do that easily in __init__ without messy code.
        # I will just write the correct __init__ directly.
        pass

    # REWRITE __init__
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained EfficientNet-B0
        # EfficientNet-B0 has ~5M params.
        # It outputs 1280-dim features (before head).
        try:
            effnet = torchvision.models.efficientnet_b0(weights="DEFAULT")
        except Exception:
            effnet = torchvision.models.efficientnet_b0(pretrained=True)
        
        # Extract features (everything before the head)
        # The model has a 'features' attribute and a 'classifier'.
        self.effnet_features = effnet.features
        # The output of effnet_features is a tensor [B, 1280, H, W]
        # We will pool it to get 1280-dim vector.
        
        # 2. Custom Lightweight CNN Branch (ResNet-style but different)
        # Let's use a "GhostNet" style or "MobileNet" style but custom.
        # Let's use a simple Conv-BN-Act block with depthwise separable convs.
        
        self.cnn_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU()
        )
        
        # Block: Depthwise 3x3, Pointwise 1x1
        class _GhostBlock(nn.Module):
            def __init__(self, in_ch, out_ch, stride=1):
                super().__init__()
                self.dw = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
                self.bn1 = nn.BatchNorm2d(in_ch)
                self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
                self.bn2 = nn.BatchNorm2d(out_ch)
                self.act = nn.SiLU()
                self.shortcut = nn.Identity()
                if in_ch != out_ch or stride != 1:
                    self.shortcut = nn.Sequential(
                        nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                        nn.BatchNorm2d(out_ch)
                    )
            def forward(self, x):
                y = self.act(self.bn1(self.dw(x)))
                y = self.bn2(self.pw(y))
                y = y + self.shortcut(x)
                return self.act(y)

        self.cnn_stage1 = nn.Sequential(
            _GhostBlock(16, 16),
            _GhostBlock(16, 16),
        )
        
        self.cnn_stage2 = nn.Sequential(
            _GhostBlock(16, 32, stride=2),
            _GhostBlock(32, 32),
        )
        
        self.cnn_stage3 = nn.Sequential(
            _GhostBlock(32, 64, stride=2),
            _GhostBlock(64, 64),
        )
        
        self.cnn_pool = nn.AdaptiveAvgPool2d(1)
        
        # 3. Fusion and Classification
        # EfficientNet feature dim: 1280
        # CNN feature dim: 64
        fused_dim = 1280 + 64
        
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(256, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # EfficientNet stream
        # EfficientNet expects [B, 3, H, W]
        f_eff = self.effnet_features(x)
        f_eff = nn.functional.adaptive_avg_pool2d(f_eff, 1).flatten(1)
        
        # CNN stream
        r = self.cnn_stem(x)
        r = self.cnn_stage1(r)
        r = self.cnn_stage2(r)
        r = self.cnn_stage3(r)
        r = self.cnn_pool(r).flatten(1)
        
        # Fusion
        fused = torch.cat([f_eff, r], dim=1)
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