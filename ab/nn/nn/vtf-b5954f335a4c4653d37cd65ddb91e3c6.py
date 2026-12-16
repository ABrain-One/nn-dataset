import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers (FIXED - Character for Character)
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
# AMP / Hyperparams (FIXED - Character for Character)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Generated Conv Block (FIXED - Character for Character)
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
# Fractal Components (FIXED - Character for Character)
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
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # We use truncate=2 to get the spatial feature map (8x8 for EfficientNet at 224 input)
        # EfficientNet-B3: 1536 channels at 8x8
        # EfficientNet-B1: 1280 channels at 8x8
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        # --- Fusion Module ---
        # We will project both to a common dimension, say 512
        self.dim = 512
        
        # Projectors to align dimensions and potentially enhance features
        # Backbone A (B3): 1536 channels
        self.proj_a = nn.Sequential(
            nn.Conv2d(1536, self.dim, kernel_size=1),
            nn.GELU()
        )
        # Backbone B (B1): 1280 channels
        self.proj_b = nn.Sequential(
            nn.Conv2d(1280, self.dim, kernel_size=1),
            nn.GELU()
        )
        
        # Cross-Attention Fusion
        # We treat the spatial dimensions as the sequence length.
        # Bidirectional cross-attention for robustness
        self.cross_attn_a_to_b = nn.MultiheadAttention(embed_dim=self.dim, num_heads=8, dropout=dropout_prob, batch_first=True)
        self.cross_attn_b_to_a = nn.MultiheadAttention(embed_dim=self.dim, num_heads=8, dropout=dropout_prob, batch_first=True)
        
        # Layer Norms for stability
        self.ln_a = nn.LayerNorm(self.dim)
        self.ln_b = nn.LayerNorm(self.dim)
        
        # FFN after attention
        self.ffn_a = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(self.dim * 2, self.dim)
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(self.dim * 2, self.dim)
        )
        
        # Final classifier
        # We will concatenate the pooled outputs of A and B after fusion
        self.classifier = nn.Linear(self.dim * 2, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get spatial features
        feat_a = self.backbone_a(x) # (B, 1536, H, W)
        feat_b = self.backbone_b(x) # (B, 1280, H, W)
        
        # Project to common dimension
        feat_a_proj = self.proj_a(feat_a) # (B, dim, H, W)
        feat_b_proj = self.proj_b(feat_b) # (B, dim, H, W)
        
        # Ensure B's spatial size matches A's if they differ (they shouldn't for same input size, but safe)
        if feat_a_proj.shape[2:] != feat_b_proj.shape[2:]:
            feat_b_proj = nn.functional.interpolate(feat_b_proj, size=feat_a_proj.shape[2:], mode='bilinear', align_corners=False)
            
        # Flatten spatial dimensions for attention
        # (B, H, W, dim)
        B, C, H, W = feat_a_proj.shape
        q_a = feat_a_proj.flatten(2).transpose(1, 2) # (B, H*W, dim)
        kv_b = feat_b_proj.flatten(2).transpose(1, 2) # (B, H*W, dim)
        
        q_b = feat_b_proj.flatten(2).transpose(1, 2)
        kv_a = feat_a_proj.flatten(2).transpose(1, 2)
        
        # Cross Attention: A attends to B
        # nn.MultiheadAttention expects (L, N, E) if batch_first=False, or (N, L, E) if batch_first=True
        # We are using batch_first=True, so input is (B, L, E)
        # q, k, v
        # Output: (B, L, E), attn_weights
        out_a, _ = self.cross_attn_a_to_b(query=q_a, key=kv_b, value=kv_b)
        
        # Cross Attention: B attends to A
        out_b, _ = self.cross_attn_b_to_a(query=q_b, key=kv_a, value=kv_a)
        
        # Residual connections and Layer Norm
        out_a = self.ln_a(q_a + out_a)
        out_b = self.ln_b(q_b + out_b)
        
        # FFN
        out_a = self.ffn_a(out_a)
        out_b = self.ffn_b(out_b)
        
        # Global Average Pooling
        # (B, dim)
        pool_a = out_a.mean(dim=1)
        pool_b = out_b.mean(dim=1)
        
        fused = torch.cat([pool_a, pool_b], dim=1)
        
        if is_probing:
            return fused
            
        return self.classifier(fused)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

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