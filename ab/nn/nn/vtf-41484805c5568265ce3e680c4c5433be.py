import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision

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
# Net (Attention Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones
        # B3: truncate=2 -> returns spatial features
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        # B1: truncate=2 -> returns spatial features
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        # We need to determine the output channels of the backbones dynamically
        # because different versions of torchvision or specific model configurations
        # might yield different channel counts (though standard is 512 for B3 and 320 for B1).
        self.infer_backbone_channels(in_shape)

        # Fusion Module
        # We project both to a shared dimension of 256 for efficient attention
        self.fusion_dim = 256
        
        # Projectors to align channels (1x1 convs)
        self.proj_a = nn.Conv2d(self.ch_a, self.fusion_dim, kernel_size=1)
        self.proj_b = nn.Conv2d(self.ch_b, self.fusion_dim, kernel_size=1)
        
        # Positional Embeddings (learnable) for the spatial grid
        # We assume a target size of 14x14 for the attention map
        self.grid_size = 14
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid_size * self.grid_size, self.fusion_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Multi-Head Cross-Attention
        # Query from A, Key/Value from B (and vice versa for symmetric fusion)
        self.attn_a = nn.MultiheadAttention(embed_dim=self.fusion_dim, num_heads=8, batch_first=True, dropout=dropout_prob)
        self.attn_b = nn.MultiheadAttention(embed_dim=self.fusion_dim, num_heads=8, batch_first=True, dropout=dropout_prob)
        
        # Layer Norms
        self.norm_a = nn.LayerNorm(self.fusion_dim)
        self.norm_b = nn.LayerNorm(self.fusion_dim)
        
        # Feed Forward Network for attention output
        self.ffn = nn.Sequential(
            nn.Linear(self.fusion_dim, self.fusion_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(self.fusion_dim * 4, self.fusion_dim),
            nn.Dropout(dropout_prob)
        )

        # Gated Fusion
        # Combine the attention-enhanced features
        self.gate_a = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.gate_b = nn.Linear(self.fusion_dim * 2, self.fusion_dim)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_backbone_channels(self, in_shape):
        """Determine output channels of the backbones by running a dummy forward pass."""
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            out_a = self.backbone_a(dummy)
            out_b = self.backbone_b(dummy)
            
            # Ensure 4D
            if out_a.dim() != 4:
                out_a = out_a.unsqueeze(-1).unsqueeze(-1)
            if out_b.dim() != 4:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            
            self.ch_a = out_a.shape[1]
            self.ch_b = out_b.shape[1]
        self.train()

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

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        
        # Extract features
        fa = self.backbone_a(x)
        fb = self.backbone_b(x)

        # Ensure 4D
        if fa.dim() != 4: fa = fa.unsqueeze(-1).unsqueeze(-1)
        if fb.dim() != 4: fb = fb.unsqueeze(-1).unsqueeze(-1)

        # Resize to target grid
        fa = F.interpolate(fa, size=(self.grid_size, self.grid_size), mode='bilinear', align_corners=False)
        fb = F.interpolate(fb, size=(self.grid_size, self.grid_size), mode='bilinear', align_corners=False)

        # Project to fusion dim
        fa = self.proj_a(fa)
        fb = self.proj_b(fb)

        # B, C, H, W -> B, H*W, C
        B, C, H, W = fa.shape
        fa_flat = fa.flatten(2).transpose(1, 2)
        fb_flat = fb.flatten(2).transpose(1, 2)

        # Add positional embeddings
        pos = self.pos_embed.expand(B, -1, -1)
        fa_flat = fa_flat + pos
        fb_flat = fb_flat + pos

        # Cross Attention
        # A attends to B
        # Q: A, K: B, V: B
        attn_out_a, _ = self.attn_a(fa_flat, fb_flat, fb_flat)
        
        # B attends to A
        # Q: B, K: A, V: A
        attn_out_b, _ = self.attn_b(fb_flat, fa_flat, fa_flat)

        # Residual + FFN
        fa_flat = self.norm_a(fa_flat + attn_out_a)
        fb_flat = self.norm_b(fb_flat + attn_out_b)
        
        fa_flat = fa_flat + self.ffn(fa_flat)
        fb_flat = fb_flat + self.ffn(fb_flat)

        # Global Average Pooling of the attention features
        fa_pooled = fa_flat.mean(dim=1) # B, C
        fb_pooled = fb_flat.mean(dim=1) # B, C

        # Gated Fusion
        # We combine the pooled vectors using a learned gate
        # gate_a determines how much of A's info to keep, modulated by B
        gate_a = torch.sigmoid(self.gate_a(torch.cat([fa_pooled, fb_pooled], dim=1)))
        gate_b = torch.sigmoid(self.gate_b(torch.cat([fb_pooled, fa_pooled], dim=1)))
        
        fa_final = fa_pooled * gate_a
        fb_final = fb_pooled * gate_b

        fused = torch.cat([fa_final, fb_final], dim=1)
        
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