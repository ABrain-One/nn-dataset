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
# Gated Cross-Attention Fusion (P2)
# -------------------------------------------------
class GatedCrossAttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, internal_dim=256, num_heads=4, dropout=0.0):
        super().__init__()
        self.internal_dim = internal_dim
        self.num_heads = num_heads
        self.head_dim = internal_dim // num_heads
        
        # Project high-dim features to low-dim "attention space"
        # This is the "low-dimensional space" mentioned in P2
        self.proj_a = nn.Linear(dim_a, internal_dim)
        self.proj_b = nn.Linear(dim_b, internal_dim)
        
        # Layer Norms for stability
        self.norm_a = nn.LayerNorm(internal_dim)
        self.norm_b = nn.LayerNorm(internal_dim)
        
        # Cross Attention: Query from A, Key/Value from B
        # Using MultiheadAttention for efficiency
        self.cross_attn_a = nn.MultiheadAttention(embed_dim=internal_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_b = nn.MultiheadAttention(embed_dim=internal_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        # Gating Mechanism
        # The gate is learned based on the attended features
        # Simple linear projection to sigmoid gate
        self.gate_a = nn.Linear(internal_dim, internal_dim)
        self.gate_b = nn.Linear(internal_dim, internal_dim)
        
        # Feed Forward
        self.ffn_a = nn.Sequential(
            nn.Linear(internal_dim, internal_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(internal_dim * 2, internal_dim),
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(internal_dim, internal_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(internal_dim * 2, internal_dim),
        )
        
        # Final Projection back to original dimensions? Or just fuse in low dim?
        # To keep parameter count low and allow the classifier to learn, we project back to a shared fusion dimension.
        # Let's project the refined low-dim features back to a common size, say 512, or just keep internal_dim?
        # The classifier takes the fused vector. Let's output 2 * internal_dim (concatenation of refined A and refined B)
        # Or better: project to a common fusion_dim, e.g., 512.
        self.fusion_dim = internal_dim # Keep it compact
        
        # Project refined low-dim features to fusion_dim
        # Actually, just concatenating the refined low-dim features (internal_dim * 2) is fine.
        # But we need to make sure the classifier input size is correct.
        # Let's output the concatenation of the gated refined features.
        
    def forward(self, x_a, x_b):
        # x_a: (B, dim_a)
        # x_b: (B, dim_b)
        
        # Project to low-dim space
        a_low = self.proj_a(x_a)
        b_low = self.proj_b(x_b)
        
        a_low = self.norm_a(a_low)
        b_low = self.norm_b(b_low)
        
        # Reshape for MHA: (B, 1, D)
        a_q = a_low.unsqueeze(1)
        b_kv = b_low.unsqueeze(1)
        
        b_q = b_low.unsqueeze(1)
        a_kv = a_low.unsqueeze(1)
        
        # Cross Attention
        attn_a, _ = self.cross_attn_a(a_q, b_kv, b_kv) # A attends to B
        attn_a = attn_a.squeeze(1)
        
        attn_b, _ = self.cross_attn_b(b_q, a_kv, a_kv) # B attends to A
        attn_b = attn_b.squeeze(1)
        
        # Residual + FFN
        a_refined = self.norm_a(a_low + attn_a)
        a_refined = a_refined + self.ffn_a(a_refined)
        
        b_refined = self.norm_b(b_low + attn_b)
        b_refined = b_refined + self.ffn_b(b_refined)
        
        # Gating
        # Gate based on the refined features
        gate_a = torch.sigmoid(self.gate_a(a_refined))
        gate_b = torch.sigmoid(self.gate_b(b_refined))
        
        # Apply Gate
        a_gated = a_refined * gate_a
        b_gated = b_refined * gate_b
        
        # Fuse: Concatenate
        fused = torch.cat([a_gated, b_gated], dim=1)
        
        return fused

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Gated_Cross_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # We will pool both to get global vectors
        # B3: 1536
        # B1: 1280
        
        dim_a = 1536
        dim_b = 1280
        
        # Gated Cross Attention Fusion
        # Internal dim 256 keeps params low.
        # Proj A: 1536*256 = 393K
        # Proj B: 1280*256 = 327K
        # MHA A: 4 * 256*256*3 (Q,K,V,O) ~ 786K
        # MHA B: ~786K
        # FFN A: 256*512*2 ~ 262K
        # FFN B: ~262K
        # Gate: 256*256*2 ~ 131K
        # Total Fusion: ~3M
        # Backbones: ~20M
        # Classifier: 512*10
        # Total: ~23M < 30M
        
        self.fusion = GatedCrossAttentionFusion(dim_a, dim_b, internal_dim=256, num_heads=4, dropout=dropout_prob)
        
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
        # Initialize fusion parameters
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Take pooled outputs from both backbones
        f_a = adaptive_pool_flatten(self.backbone_a(x)) # 1536
        f_b = adaptive_pool_flatten(self.backbone_b(x)) # 1280
        
        # Gated Cross Attention Fusion
        fused = self.fusion(f_a, f_b)
        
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