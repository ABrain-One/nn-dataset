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
        super().__init__()
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.block(x))

# -------------------------------------------------
# Attention Fusion Module (Lightweight)
# -------------------------------------------------
class AttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, num_heads=4, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_a // num_heads
        
        # Project B to A's dimension for cross-attention
        self.proj_b = nn.Linear(dim_b, dim_a)
        
        # Cross Attention: Query from A, Key/Value from B
        # We use nn.MultiheadAttention for simplicity and efficiency
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim_a, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        # FeedForward network for the fused representation
        self.ffn = nn.Sequential(
            nn.Linear(dim_a, dim_a * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_a * 2, dim_a),
            nn.Dropout(dropout)
        )
        
        # Layer Norm
        self.norm1 = nn.LayerNorm(dim_a)
        self.norm2 = nn.LayerNorm(dim_a)
        
        # Final projection to combine A and fused part
        self.fuse_proj = nn.Linear(dim_a * 2, dim_a) # Concat A and Fused
        
    def forward(self, x_a, x_b):
        # x_a: (B, dim_a)
        # x_b: (B, dim_b)
        
        # Project x_b to dim_a
        x_b_proj = self.proj_b(x_b)
        
        # Reshape for MultiheadAttention: (B, 1, dim_a)
        q = x_a.unsqueeze(1)
        k = x_b_proj.unsqueeze(1)
        v = x_b_proj.unsqueeze(1)
        
        # Cross Attention
        attn_out, _ = self.cross_attn(q, k, v)
        attn_out = attn_out.squeeze(1) # (B, dim_a)
        
        # Residual connection
        x = self.norm1(x_a + attn_out)
        
        # Feed Forward
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        # Concatenate original A and processed X (which contains info from B)
        fused = torch.cat([x_a, x], dim=1)
        fused = self.fuse_proj(fused)
        
        return fused

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # We use truncate=1 to get the spatial feature maps (1280 channels for B3, 1280 for B1)
        # Wait, efficientnet_b3 has 1536 output channels. efficientnet_b1 has 1280.
        # The original code used truncate=1 (default) which keeps the spatial map.
        # Let's stick to the original backbone setup to ensure pretrained weights are loaded correctly.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # We will pool both to get global vectors
        # B3: 1536
        # B1: 1280
        
        dim_a = 1536
        dim_b = 1280
        
        # Lightweight Attention Fusion
        # We reduce the internal dimension of the fusion to save parameters.
        # Instead of projecting B to 1536, we can project both to a smaller dimension?
        # Or just keep it simple. The previous attempt was 45M because of the FFN (1536*2*1536*2 ~ 9M) and Proj (1280*1536 ~ 2M) and MHA (1536*1536*4 ~ 9M).
        # Total ~ 20M for fusion + 20M backbones = 40M+.
        
        # To save params, let's use a simpler fusion:
        # 1. Project B to A (1280 -> 1536): ~2M
        # 2. Bilinear Cross Attention (no MHA, just dot product + sigmoid gate)
        # 3. Gated Linear Unit
        
        self.fusion = nn.Sequential(
            nn.Linear(dim_b, dim_a), # Project B to A
            nn.GELU()
        )
        
        # Cross Attention via Bilinear
        self.W_q = nn.Linear(dim_a, dim_a, bias=False)
        self.W_k = nn.Linear(dim_a, dim_a, bias=False)
        self.W_v = nn.Linear(dim_a, dim_a, bias=False)
        
        # This is still heavy. Let's use a "Gated Fusion" which is cheaper.
        # Gate = sigmoid(W_g [A, B])
        # Out = Gate * A + (1-Gate) * B_proj
        
        # Let's try a simple SE-like fusion on the concatenated vector.
        # Concat A (1536) and B (1280) -> 2816
        # SE Block:
        # FC1: 2816 -> 2816/8 = 352
        # FC2: 352 -> 2816
        # Params: 2816*352 + 352*2816 = ~2M
        
        # Then Classifier: 2816 -> 10
        
        # Let's implement this SE-Fusion. It is robust and cheap.
        
        self.fuse_dim = dim_a + dim_b
        reduction = 8
        hidden_dim = self.fuse_dim // reduction
        
        self.se_fc1 = nn.Linear(self.fuse_dim, hidden_dim)
        self.se_fc2 = nn.Linear(hidden_dim, self.fuse_dim)
        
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
        nn.init.kaiming_uniform_(self.se_fc1.weight, a=np.sqrt(5))
        nn.init.zeros_(self.se_fc1.bias)
        nn.init.kaiming_uniform_(self.se_fc2.weight, a=np.sqrt(5))
        nn.init.zeros_(self.se_fc2.bias)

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
        
        # Concat
        fused_input = torch.cat([f_a, f_b], dim=1) # 2816
        
        # SE Fusion
        h = self.se_fc1(fused_input)
        h = nn.GELU()(h)
        h = self.se_fc2(h)
        h = nn.Sigmoid()(h)
        
        # Recalibrate
        fused = fused_input * h
        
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