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
# Cross-Attention Fusion Module
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    """
    Fuses two feature maps (B, C1, H, W) and (B, C2, H, W) using multi-head cross-attention.
    """
    def __init__(self, dim_a, dim_b, dim_out, num_heads=4, dropout=0.0):
        super().__init__()
        
        # Project to common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Attention layers
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        assert dim_out % num_heads == 0, "dim_out must be divisible by num_heads"
        
        # Q, K, V projections
        self.q_proj = nn.Linear(dim_out, dim_out, bias=False)
        self.k_proj = nn.Linear(dim_out, dim_out, bias=False)
        self.v_proj = nn.Linear(dim_out, dim_out, bias=False)
        self.out_proj = nn.Linear(dim_out, dim_out, bias=False)
        
        # FFN after attention
        self.norm1 = nn.LayerNorm(dim_out)
        self.norm2 = nn.LayerNorm(dim_out)
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, dim_out * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_out * 2, dim_out),
            nn.Dropout(dropout)
        )
        
        # Learnable gating for residual
        self.gate_a = nn.Parameter(torch.tensor(0.5))
        self.gate_b = nn.Parameter(torch.tensor(0.5))
        
        # Initialize weights
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, x_a, x_b):
        # x_a: (B, C1, H, W), x_b: (B, C2, H, W)
        B, C1, H, W = x_a.shape
        
        # Project to common dim
        h_a = self.proj_a(x_a)  # (B, D, H, W)
        h_b = self.proj_b(x_b)  # (B, D, H, W)
        
        D = h_a.shape[1]
        
        # Reshape to (B, L, D) where L = H*W
        h_a_flat = h_a.flatten(2).transpose(1, 2)  # (B, L, D)
        h_b_flat = h_b.flatten(2).transpose(1, 2)  # (B, L, D)
        
        L = h_a_flat.shape[1]
        
        # Multi-head attention
        # Q from A, K/V from B (cross-attention)
        q = self.q_proj(h_a_flat)  # (B, L, D)
        k = self.k_proj(h_b_flat)  # (B, L, D)
        v = self.v_proj(h_b_flat)  # (B, L, D)
        
        # Reshape for multi-head: (B, num_heads, L, head_dim)
        q = q.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Scaled dot-product attention
        scale = self.head_dim ** 0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale  # (B, heads, L, L)
        attn = torch.softmax(attn, dim=-1)
        
        # Apply attention to values
        attn_out = torch.matmul(attn, v)  # (B, heads, L, head_dim)
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, L, D)  # (B, L, D)
        
        attn_out = self.out_proj(attn_out)
        
        # Add residual with gating
        # We want to fuse A and B. Let's use the attention output (which encodes B's info into A) 
        # and also keep a direct projection of B.
        
        # Reshape back to (B, D, H, W)
        attn_out_map = attn_out.transpose(1, 2).reshape(B, D, H, W)
        
        # Combine: Gated sum of original A and attention-enhanced A
        # Actually, let's output a fused feature map.
        # We can just return the attention output as the fused representation, 
        # or combine it with the original features.
        
        # Let's use a simple gated combination of the projected A and the cross-attention output.
        # But we also need to include B's direct information.
        
        # Alternative: Output = LayerNorm(Proj(A) + CrossAttn(Proj(A), Proj(B)))
        # This is standard Transformer block style.
        
        h_a_norm = self.norm1(h_a_flat + attn_out)
        
        # FFN
        ffn_out = self.ffn(h_a_norm)
        h_a_final = self.norm2(h_a_norm + ffn_out)
        
        # Reshape back to map
        h_a_final_map = h_a_final.transpose(1, 2).reshape(B, D, H, W)
        
        # We also want to capture B's direct features. Let's add a gated version of B.
        # Since h_b_flat is (B, L, D), let's project it through a simple linear/conv to match.
        # Actually, let's just add the mean of B or a projected B.
        
        # Simpler approach: The output is the fused feature map from A's perspective enriched by B.
        # But we lose B's direct spatial info if we only return A-based.
        
        # Let's return the concatenation of global pooled A and global pooled B?
        # No, the task says "Redesign HOW the outputs... are taken and combined".
        
        # Let's return the fused spatial map (B, D, H, W).
        # The caller will pool it.
        
        return h_a_final_map

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Cross_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Truncate=1 means we get the feature map before the final head.
        # EfficientNet-B3 feature map channels: 1536 (for B3)
        # EfficientNet-B1 feature map channels: 1280 (for B1)
        
        # We need to know the spatial size.
        # For 256x256 input, EfficientNet typically outputs 16x16 or similar depending on stride.
        # Let's probe to be safe, or assume standard.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # We will determine dimensions dynamically
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 256, 256).to(self.device)
            
            # Probe backbones
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Ensure 4D
            if feat_a.dim() == 2: feat_a = feat_a.unsqueeze(-1).unsqueeze(-1)
            if feat_b.dim() == 2: feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
            
            # Resize to common spatial size (16x16 is safe for 256 input)
            H, W = 16, 16
            feat_a = nn.functional.interpolate(feat_a, size=(H, W), mode='bilinear', align_corners=False)
            feat_b = nn.functional.interpolate(feat_b, size=(H, W), mode='bilinear', align_corners=False)
            
            C_a = feat_a.shape[1]
            C_b = feat_b.shape[1]
            
            # Fusion dimension
            dim_out = 512  # Fixed fusion dimension
            num_heads = 4
            
            self.fusion = CrossAttentionFusion(C_a, C_b, dim_out, num_heads=num_heads, dropout=0.0)
            
            # Classifier
            # We pool the fused map to (1,1) then flatten
            fused_dim = dim_out
            self.classifier = nn.Linear(fused_dim, num_classes)
            
            # Initialize classifier
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)

        self.train()

    def _init_params(self):
        # Handled in infer_dimensions_dynamically for classifier, 
        # and standard init for rest.
        pass

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get feature maps
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)
        
        # Ensure 4D
        if f_a.dim() == 2: f_a = f_a.unsqueeze(-1).unsqueeze(-1)
        if f_b.dim() == 2: f_b = f_b.unsqueeze(-1).unsqueeze(-1)
        
        # Resize to common spatial resolution
        H, W = 16, 16
        f_a = nn.functional.interpolate(f_a, size=(H, W), mode='bilinear', align_corners=False)
        f_b = nn.functional.interpolate(f_b, size=(H, W), mode='bilinear', align_corners=False)
        
        # Fuse
        fused_map = self.fusion(f_a, f_b)  # (B, D, H, W)
        
        # Pool
        fused = adaptive_pool_flatten(fused_map)
        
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