import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

class _Backbone(nn.Module):
    def __init__(self, name, truncate=1, in_ch=3):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(name, weights="DEFAULT")
        else:
            self.m = torchvision.models.__dict__[name](pretrained=True)
        if truncate:
            children = list(self.m.children())
            self.m = nn.Sequential(*children[:-truncate])
        self.adapt = nn.Conv2d(in_ch, 3, 1) if in_ch != 3 else nn.Identity()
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

class _SAB(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        return self.norm(out + x)

class _MLP(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class _PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_ch=3, dim=192):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # 1. Pretrained CNN Backbone (ResNet50)
        self.backbone = _Backbone("resnet50", truncate=1).to(device)
        self.dim_bb = self.backbone.probe(torch.zeros(1, 3, 224, 224, device=device))

        # 2. Vision Transformer Stream
        # Input is 256x256. Patch size 16 -> 16x16 grid = 256 tokens.
        dim = 192
        depth = 4
        heads = 6
        mlp_ratio = 4.0
        self.patch_embed = _PatchEmbed(16, 3, dim)
        
        # pos_embed includes the CLS token position (index 0) + 256 patch positions
        self.pos_embed = nn.Parameter(torch.zeros(1, 257, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        self.pos_drop = nn.Dropout(p=drop)
        
        self.blocks = nn.ModuleList([
            nn.Sequential(
                _SAB(dim, heads),
                nn.LayerNorm(dim),
                _MLP(dim, int(dim * mlp_ratio), drop)
            ) for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.vit_drop = nn.Dropout(drop)

        # 3. Fusion Classifier
        fused_dim = self.dim_bb + dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
        )

        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # CNN Stream
        f_cnn = self.backbone(x)
        
        # ViT Stream
        B, C, H, W = x.shape
        # Ensure ViT input is 256x256 for fixed pos_embed
        if H != 256 or W != 256:
            x = nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
        
        x_vit, H_p, W_p = self.patch_embed(x)
        
        # Add CLS token and positional embeddings
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_vit = torch.cat([cls_tokens, x_vit], dim=1)
        x_vit = x_vit + self.pos_embed
        x_vit = self.pos_drop(x_vit)
        
        for blk in self.blocks:
            x_vit = blk(x_vit)
            
        x_vit = self.norm(x_vit)
        # Take CLS token
        f_vit = x_vit[:, 0]
        f_vit = self.vit_drop(f_vit)
        
        fused = torch.cat([f_cnn, f_vit], dim=1)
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