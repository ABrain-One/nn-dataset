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
# New: Cross-Attention Fusion Module
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, hidden_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        # Project backbone A (pooled) and B (pooled) to a common dimension
        self.proj_a = nn.Linear(dim_a, hidden_dim)
        self.proj_b = nn.Linear(dim_b, hidden_dim)
        
        # Cross-Attention: Query from A, Key/Value from B (and vice versa)
        # We use multi-head attention for better representation
        self.attn_a_to_b = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_b_to_a = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        
        # Feedforward networks after attention
        self.ffn_a = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Layer Norms
        self.norm1_a = nn.LayerNorm(hidden_dim)
        self.norm2_a = nn.LayerNorm(hidden_dim)
        self.norm1_b = nn.LayerNorm(hidden_dim)
        self.norm2_b = nn.LayerNorm(hidden_dim)
        
        # Final projection back to original dimensions (or keep hidden_dim and concat)
        # Let's output hidden_dim from both and concat
        self.out_a = nn.Linear(hidden_dim, hidden_dim)
        self.out_b = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_a, x_b):
        # x_a: [B, dim_a], x_b: [B, dim_b]
        # Project to common dim
        h_a = self.proj_a(x_a)
        h_b = self.proj_b(x_b)
        
        # Add positional embedding? No, these are pooled vectors.
        # Reshape for MHA: [B, 1, hidden_dim]
        h_a_seq = h_a.unsqueeze(1)
        h_b_seq = h_b.unsqueeze(1)
        
        # Attention A -> B: Query A, Key/Value B
        # nn.MultiheadAttention expects (L, N, E) or (N, L, E) with batch_first
        # Here L=1 (single vector), N=B
        # We want to attend to B's features using A's query.
        # Output shape: [B, 1, hidden_dim]
        attn_out_a, _ = self.attn_a_to_b(query=h_a_seq, key=h_b_seq, value=h_b_seq)
        attn_out_a = attn_out_a.squeeze(1) # [B, hidden_dim]
        
        # Attention B -> A: Query B, Key/Value A
        attn_out_b, _ = self.attn_b_to_a(query=h_b_seq, key=h_a_seq, value=h_a_seq)
        attn_out_b = attn_out_b.squeeze(1) # [B, hidden_dim]
        
        # Residual + Norm + FFN
        h_a = self.norm1_a(h_a + attn_out_a)
        h_a = self.norm2_a(h_a + self.ffn_a(h_a))
        
        h_b = self.norm1_b(h_b + attn_out_b)
        h_b = self.norm2_b(h_b + self.ffn_b(h_b))
        
        h_a = self.out_a(h_a)
        h_b = self.out_b(h_b)
        
        return h_a, h_b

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

        # Backbone A: EfficientNet-B3 (truncate=1 keeps pooled vector)
        # Output dim: 1536
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        dim_a = 1536

        # Backbone B: EfficientNet-B1 (truncate=1 keeps pooled vector)
        # Output dim: 1280
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        dim_b = 1280

        # Cross-Attention Fusion Module
        hidden_dim = 256
        num_heads = 4
        self.fusion = CrossAttentionFusion(dim_a, dim_b, hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout_prob)
        
        # Total fused dim: 2 * hidden_dim
        fused_dim = 2 * hidden_dim

        self.classifier = nn.Linear(fused_dim, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        # No longer needed as we know dims statically, but kept for compatibility if needed
        pass

    def _init_params(self):
        # Initialize new layers
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Initialize classifier
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get pooled features from both backbones
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # Fuse using Cross-Attention
        fused_a, fused_b = self.fusion(f_a, f_b)
        fused = torch.cat([fused_a, fused_b], dim=1)
        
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