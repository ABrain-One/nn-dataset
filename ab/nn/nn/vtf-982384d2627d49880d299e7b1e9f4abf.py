import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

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
# Spatial Cross-Attention Fusion
# -------------------------------------------------
class SpatialCrossAttention(nn.Module):
    """
    Takes two feature maps (B, C, H, W).
    Projects B to C_A channels.
    Performs cross-attention where Q comes from A, K/V from B.
    Output is refined A features.
    """
    def __init__(self, dim_a, dim_b, dim_out, heads=8):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        
        # Align channels: Project B to dim_a first? Or project both to dim_out?
        # Let's project both to dim_out for the attention mechanism.
        # But we need to keep spatial dims.
        
        # 1x1 Conv to align channels to dim_out
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1)
        
        # Attention projections
        self.q_proj = nn.Linear(dim_out, dim_out)
        self.k_proj = nn.Linear(dim_out, dim_out)
        self.v_proj = nn.Linear(dim_out, dim_out)
        
        self.out_proj = nn.Linear(dim_out, dim_out)
        
        # Gating for the output of this block
        self.gate = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.ln = nn.LayerNorm(dim_out)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Initialize out_proj to be near identity to preserve features initially?
        # Actually, zero init for out_proj is safer to start as residual.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_a, x_b):
        # x_a: (B, C_A, H, W)
        # x_b: (B, C_B, H, W)
        
        B, C_A, H, W = x_a.shape
        
        # Project to common dim
        fa = self.proj_a(x_a) # (B, D, H, W)
        fb = self.proj_b(x_b) # (B, D, H, W)
        
        # Flatten spatial dims for attention: (B, HW, D)
        fa_flat = fa.flatten(2).transpose(1, 2)
        fb_flat = fb.flatten(2).transpose(1, 2)
        
        # Q from A, K/V from B
        q = self.q_proj(fa_flat)
        k = self.k_proj(fb_flat)
        v = self.v_proj(fb_flat)
        
        # Scaled Dot Product Attention
        H_heads = self.heads
        D = self.dim_out
        hd = self.head_dim
        
        q = q.reshape(B, -1, H_heads, hd).permute(0, 2, 1, 3)
        k = k.reshape(B, -1, H_heads, hd).permute(0, 2, 1, 3)
        v = v.reshape(B, -1, H_heads, hd).permute(0, 2, 1, 3)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, -1, D)
        
        # Project out
        out = self.out_proj(out)
        
        # Residual connection (fa_flat is the input to Q, so we add back the projected A)
        # Wait, fa_flat is (B, HW, D). out is (B, HW, D).
        fa_refined = fa_flat + out
        
        # Apply LayerNorm
        fa_refined = self.ln(fa_refined)
        
        # Reshape back to 4D
        fa_refined = fa_refined.transpose(1, 2).reshape(B, D, H, W)
        
        # Gated Fusion: Combine refined A and original A (or B?)
        # Let's fuse the refined A with the original A to allow the gate to decide how much attention to use.
        # gate input: cat(refined_A, original_A)
        gate_in = torch.cat([fa_refined, fa], dim=1)
        g = self.gate(gate_in)
        
        fused = g * fa_refined + (1 - g) * fa
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SpatialCrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial features (B, C, H, W)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Check spatial dims match (they should, both downsample by 32)
            # If not, we'd need interpolation, but EfficientNet usually aligns.
            if feat_a.shape[2:] != feat_b.shape[2:]:
                # Resize B to match A
                feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
                # Note: In forward we must handle this. For now, assume they match or handle in forward.
                
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            H, W = feat_a.shape[2], feat_a.shape[3]
            
            # Target dim for attention. 
            # 1536 is large. Let's project to 512 for efficiency.
            dim_out = 512
            
        self.fusion = SpatialCrossAttention(dim_a, dim_b, dim_out, heads=8).to(self.device)
        
        # After fusion, we have a (B, 512, H, W) map.
        # We need to pool it. Let's use a learned attention pooling or just GAP.
        # To keep it simple and effective, let's do GAP then a Linear layer.
        # Or, we can do a small FC on the pooled vector.
        
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
        # Initialize classifier
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)
        
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Ensure spatial dimensions match
        if feat_a.shape[2:] != feat_b.shape[2:]:
            feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
        
        # Fuse
        fused_map = self.fusion(feat_a, feat_b)
        
        # Pool
        vec = fused_map.mean(dim=[2, 3])
        
        if is_probing: return vec
        return self.classifier(vec)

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