import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower(): continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4: return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3: return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# New Blocks: Cross-Attention Fusion
# -------------------------------------------------
class CrossAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.scale = dim ** -0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x, context):
        # x: [B, L, D] (Query)
        # context: [B, L', D] (Key, Value)
        B, N, _ = x.shape
        M = context.shape[1]
        
        q = self.to_q(x).view(B, N, self.heads, -1).permute(0, 2, 1, 3)
        k = self.to_k(context).view(B, M, self.heads, -1).permute(0, 2, 1, 3)
        v = self.to_v(context).view(B, M, self.heads, -1).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        out = self.to_out(out)
        return self.proj_drop(out)

class FusionBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, heads=heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context):
        # x is query, context is key/value
        h = self.norm1(x)
        x = x + self.attn(h, context)
        h = self.norm2(x)
        x = x + self.ffn(h)
        return x

# -------------------------------------------------
# Net (Cross-Attention Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: ResNet18 (Smaller, efficient spatial features)
        self.backbone_a = TorchVision("resnet18", in_channels=3).to(device)

        # Backbone B: EfficientNet_B0 (Smaller, efficient features)
        self.backbone_b = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # We will fuse features from both backbones.
        # We extract features, project them to a common dimension (256),
        # and use Cross-Attention to fuse them.
        self.feat_dim = 256
        
        # Projectors to common dimension
        # ResNet18 output is 512 channels
        self.proj_a = nn.Sequential(
            nn.Conv2d(512, self.feat_dim, 1, bias=False),
            nn.BatchNorm2d(self.feat_dim),
            nn.GELU()
        )
        
        # EfficientNet_B0 output is 1280 channels
        self.proj_b = nn.Sequential(
            nn.Conv2d(1280, self.feat_dim, 1, bias=False),
            nn.BatchNorm2d(self.feat_dim),
            nn.GELU()
        )

        # Fusion blocks
        self.fusion_block1 = FusionBlock(self.feat_dim, heads=8, dropout=dropout_prob).to(device)
        self.fusion_block2 = FusionBlock(self.feat_dim, heads=8, dropout=dropout_prob).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        for m in self.proj_a.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        for m in self.proj_b.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get features from Backbone A (ResNet18)
        f_a = self.backbone_a(x)
        if f_a.dim() == 2:
            f_a = f_a.unsqueeze(-1).unsqueeze(-1)
        # ResNet18 output is 512 channels
        f_a = self.proj_a(f_a)
        
        # Get features from Backbone B (EfficientNet_B0)
        f_b = self.backbone_b(x)
        if f_b.dim() == 2:
            f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        # EfficientNet_B0 output is 1280 channels
        f_b = self.proj_b(f_b)
        
        # Ensure same spatial size for attention
        # ResNet18 output is 7x7, EfficientNet_B0 is 7x7 (for 224x224)
        # But let's be safe and interpolate if needed
        if f_a.shape[-2:] != f_b.shape[-2:]:
            f_b = F.interpolate(f_b, size=f_a.shape[-2:], mode='bilinear', align_corners=False)
        
        # Flatten spatial dimensions for attention
        B, C, H, W = f_a.shape
        f_a_flat = f_a.flatten(2).transpose(1, 2) # [B, H*W, C]
        f_b_flat = f_b.flatten(2).transpose(1, 2) # [B, H*W, C]
        
        # Cross Attention: Query from A, Key/Value from B
        fused = self.fusion_block1(f_a_flat, f_b_flat)
        fused = self.fusion_block2(fused, f_b_flat)
        
        # Global Average Pooling
        fused = fused.mean(dim=1)
        
        if is_probing: return fused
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