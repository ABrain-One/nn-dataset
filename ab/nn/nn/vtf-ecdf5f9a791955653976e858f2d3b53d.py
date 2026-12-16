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
    return x.flatten(1) if x.ndim > 4 else x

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
# Cross-Attention Block for Feature Fusion
# -------------------------------------------------
class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale = dim // num_heads ** 0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm1 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, y):
        # x: (B, N, C) - Query
        # y: (B, M, C) - Key/Value
        B, N, C = x.shape
        B, M, C = y.shape
        
        q = self.q_proj(x).view(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k_proj(y).view(B, M, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v_proj(y).view(B, M, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
        out = self.out_proj(out)
        
        # Residual connection
        return self.norm1(x + out)

# -------------------------------------------------
# Net (Multi-Scale Cross-Attention Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet B0 (Strong global features, small)
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # Backbone B: ResNet18 (Strong local/multi-scale features, small)
        self.backbone_b = TorchVision("resnet18", in_channels=3, unwrap=False).to(device)
        # We need to access layers of resnet18. Since we didn't unwrap, we can access .layer1 etc.
        # But TorchVision wrapper with unwrap=False keeps the head. We need to be careful.
        # Let's just use the standard ResNet18 structure manually for feature extraction.
        # ResNet18: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        # We want layer1, layer2, layer3, layer4.
        
        # EfficientNet B0 final feature map is 7x7x1280 (for 224 input).
        # ResNet18 layers output dims: 64 (L1), 128 (L2), 256 (L3), 512 (L4)
        
        # Fusion: Cross-Attention
        # We will take the final feature of EfficientNet (global) and the multi-scale features of ResNet.
        # To make dimensions compatible for cross-attention, we project them to a common dimension.
        # Let's use dim=128 for the attention block to save params.
        
        # EfficientNet B0 final output dim: 1280
        # ResNet18 layers output dims: 64 (L1), 128 (L2), 256 (L3), 512 (L4)
        
        # We will flatten the spatial features of ResNet and EfficientNet to use in attention?
        # Or keep them as sequences?
        # EfficientNet final is 7x7 = 49 tokens.
        # ResNet L4 is 7x7 = 49 tokens.
        # ResNet L3 is 14x14 = 196 tokens.
        
        # Let's use L3 and L4 from ResNet and Final from EfficientNet.
        # Project all to 128 channels.
        
        self.proj_eff = nn.Conv2d(1280, 128, kernel_size=1)
        self.proj_res_l3 = nn.Conv2d(256, 128, kernel_size=1)
        self.proj_res_l4 = nn.Conv2d(512, 128, kernel_size=1)
        
        # Cross Attention: Query from EfficientNet, Key/Value from ResNet (L3+L4 concatenated)
        # EfficientNet tokens: 49
        # ResNet tokens: 196 + 49 = 245
        # This allows EfficientNet global context to attend to ResNet local details.
        
        self.cross_attn = CrossAttentionBlock(dim=128, num_heads=4, dropout=dropout_prob)
        
        # After attention, we have a sequence of 49 tokens (from EffNet query) with enriched info from ResNet.
        # We also want to keep the raw features.
        
        # Classifier head
        # Input: 49 * 128 (attended) + 1280 (raw eff) + 256 (raw res l3 avg) + 512 (raw res l4 avg)
        # Let's keep it simple: Flatten the attended features (49*128) and concat with global avg pooled raw features.
        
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

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. EfficientNet Branch
        f_eff = self.backbone_a(x) # (B, 1280, 7, 7)
        if f_eff.dim() == 2:
            f_eff = f_eff.unsqueeze(-1).unsqueeze(-1)
        
        # 2. ResNet Branch (Multi-Scale)
        # Accessing layers of self.backbone_b.m (since unwrap=False)
        resnet = self.backbone_b.m
        x_res = resnet.conv1(x)
        x_res = resnet.bn1(x_res)
        x_res = resnet.relu(x_res)
        x_res = resnet.maxpool(x_res)
        
        l1 = resnet.layer1(x_res)
        l2 = resnet.layer2(l1)
        l3 = resnet.layer3(l2)
        l4 = resnet.layer4(l3)
        
        # Project to common dim 128
        p_eff = self.proj_eff(f_eff) # (B, 128, 7, 7)
        p_l3 = self.proj_res_l3(l3)  # (B, 128, 14, 14)
        p_l4 = self.proj_res_l4(l4)  # (B, 128, 7, 7)
        
        # Flatten to sequences for Attention
        # Eff: (B, 49, 128)
        seq_eff = p_eff.flatten(2).transpose(1, 2)
        
        # Res: (B, 196, 128) and (B, 49, 128)
        seq_l3 = p_l3.flatten(2).transpose(1, 2)
        seq_l4 = p_l4.flatten(2).transpose(1, 2)
        
        # Concatenate ResNet sequences
        seq_res = torch.cat([seq_l3, seq_l4], dim=1) # (B, 245, 128)
        
        # Cross Attention: Query=Eff, KV=Res
        attended = self.cross_attn(seq_eff, seq_res) # (B, 49, 128)
        
        # Flatten attended
        attended_flat = attended.flatten(1) # (B, 6272)
        
        # Global Avg Pool of raw features
        g_eff = adaptive_pool_flatten(f_eff) # (B, 1280)
        g_l3 = adaptive_pool_flatten(l3)     # (B, 256)
        g_l4 = adaptive_pool_flatten(l4)     # (B, 512)
        
        fused = torch.cat([attended_flat, g_eff, g_l3, g_l4], dim=1)
        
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