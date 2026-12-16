import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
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
# Generated Conv Block (Crucial Fix)
# -------------------------------------------------
def drop_conv3x3_block(in_channels, out_channels, stride=1, padding=1, bias=False, dropout_prob=0.0):
    return nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.GELU(),
        nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
    )

# -------------------------------------------------
# Fractal Components (Using drop_conv3x3_block)
# -------------------------------------------------
class FractalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.num_columns = int(num_columns)
        depth = 2 ** max(self.num_columns - 1, 0)
        blocks = []
        for i in range(depth):
            level = nn.ModuleList()
            for j in range(self.num_columns):
                if (i + 1) % (2 ** j) == 0:
                    in_ch_ij = in_channels if (i + 1 == 2 ** j) else out_channels
                    level.append(drop_conv3x3_block(in_ch_ij, out_channels, dropout_prob=dropout_prob))
            blocks.append(level)
        self.blocks = nn.ModuleList(blocks)
        self.use_checkpoint_per_subblock = False

    def forward(self, x):
        outs = [x] * self.num_columns
        for level_block in self.blocks:
            outs_i = [blk(inp) for blk, inp in zip(level_block, outs)]
            joined = torch.stack(outs_i, dim=0).mean(dim=0)
            outs[:len(level_block)] = [joined] * len(level_block)
        return outs[0]

class FractalUnit(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.block(x))

# -------------------------------------------------
# New Fusion Components
# -------------------------------------------------
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        scale = qk_scale or self.head_dim ** -0.5
        self.scale = scale

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, q, kv):
        B, N, C = q.shape
        q = self.qkv(q).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = q[0], q[1], q[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class GatedFusionUnit(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        # Map both inputs to a common dimension
        self.proj_q = nn.Linear(dim, dim)
        self.proj_kv = nn.Linear(dim, dim)
        
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, dropout=dropout)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        
        # Final projection
        self.out_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x_a, x_b):
        # x_a, x_b are [B, N, C]
        q = self.proj_q(x_a)
        kv = self.proj_kv(x_b)
        
        # Cross attention: Q from A, K,V from B
        attn_out = self.cross_attn(q, kv)
        
        # Combine for gating
        gate_input = torch.cat([x_a, attn_out], dim=-1)
        gate_val = self.gate(gate_input)
        
        # Gated fusion
        fused = gate_val * x_a + (1 - gate_val) * attn_out
        
        fused = self.out_proj(fused)
        fused = self.norm2(fused + self.norm1(fused))
        
        return fused

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Store dropout for later use in dynamic inference
        self.dropout_prob = dropout_prob

        # --- Backbones ---
        # We need spatial features for both. 
        # EfficientNet-B3 and B1 both end with a large feature map.
        # Using truncate=2 keeps the spatial dimensions.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        # We need to know the output channels of the backbones to set up the fusion.
        # We will infer this dynamically.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe backbones
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Determine channels and spatial size
            # EfficientNet outputs are typically [B, C, H, W]
            ch_a = feat_a.shape[1]
            ch_b = feat_b.shape[1]
            h_a, w_a = feat_a.shape[2], feat_a.shape[3]
            h_b, w_b = feat_b.shape[2], feat_b.shape[3]
            
            # We will resize B to match A's spatial dimensions for attention
            # Or we can flatten both to [B, N, C]
            # Let's use a common spatial resolution, e.g., 14x14 or whatever A is.
            # EfficientNet-B3 final spatial is usually 7x7 or 14x14 depending on input size and stride.
            # With 224 input, B3 is 7x7 (5120 ch), B1 is 7x7 (1280 ch).
            
            # Let's standardize to 14x14 (196 tokens) for robustness and to allow finer attention.
            target_h, target_w = 14, 14
            
            # We will project channels to a common dimension, e.g., 256 or 512.
            # Let's pick 512 for a balance of capacity and speed.
            fusion_dim = 512
            
            self.proj_a = nn.Linear(ch_a, fusion_dim)
            self.proj_b = nn.Linear(ch_b, fusion_dim)
            
            # Gated Fusion Unit
            self.fusion = GatedFusionUnit(fusion_dim, num_heads=8, dropout=self.dropout_prob)
            
            # Pooling after fusion
            # We can pool the fused features (196 tokens) to a vector.
            # Or keep them and use a linear layer.
            # Let's pool to a vector for the classifier to reduce parameters and regularize.
            # But wait, the classifier input dimension needs to be known.
            # If we pool to 1x1, dim is fusion_dim.
            # If we flatten, dim is 196 * fusion_dim.
            # Flattening might be too large. Let's pool.
            
            # Actually, let's try to keep some spatial info or just pool.
            # The original used a linear layer on concatenated pooled vectors.
            # Let's output the pooled fused vector.
            
            # We need to know the output shape of the fusion module to build the classifier.
            # Fusion outputs [B, N, fusion_dim].
            # We will pool this to [B, fusion_dim].
            dim_fused = fusion_dim
            
        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        # Init new parameters
        for m in [self.proj_a, self.proj_b, self.fusion, self.classifier]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
                else:
                    nn.init.zeros_(p)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get spatial features
        f_a = self.backbone_a(x) # [B, C_a, H_a, W_a]
        f_b = self.backbone_b(x) # [B, C_b, H_b, W_b]
        
        # Resize to common spatial size (14x14)
        # Use bilinear interpolation for better quality
        f_a = torch.nn.functional.interpolate(f_a, size=(14, 14), mode='bilinear', align_corners=False)
        f_b = torch.nn.functional.interpolate(f_b, size=(14, 14), mode='bilinear', align_corners=False)
        
        # Flatten to [B, N, C]
        B, C_a, H, W = f_a.shape
        f_a_flat = f_a.flatten(2).transpose(1, 2) # [B, 196, C_a]
        f_b_flat = f_b.flatten(2).transpose(1, 2) # [B, 196, C_b]
        
        # Project to common dimension
        q_a = self.proj_a(f_a_flat) # [B, 196, 512]
        kv_b = self.proj_b(f_b_flat) # [B, 196, 512]
        
        # Gated Fusion with Cross Attention
        fused = self.fusion(q_a, kv_b) # [B, 196, 512]
        
        # Pool to vector
        out = fused.mean(dim=1) # [B, 512]
        
        if is_probing: return out
        return self.classifier(out)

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