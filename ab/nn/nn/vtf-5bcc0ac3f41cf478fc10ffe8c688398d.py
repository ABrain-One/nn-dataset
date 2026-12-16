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
# Fusion Module: Token-level Cross-Attention + Gated Pooling
# -------------------------------------------------
class MultiScaleTokenFusion(nn.Module):
    def __init__(self, dim_a, dim_b, hidden_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # 1. Channel Projections to align dimensions
        self.proj_a = nn.Linear(dim_a, hidden_dim)
        self.proj_b = nn.Linear(dim_b, hidden_dim)
        
        # 2. Token Mixing via Cross-Attention
        # We use a single cross-attention block where the sequence is [A_tokens, B_tokens]
        # This allows tokens from A to attend to B and vice versa in one pass.
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Layer Norms (Pre-Norm style for stability)
        self.ln_attn = nn.LayerNorm(hidden_dim)
        self.ln_ffn = nn.LayerNorm(hidden_dim)
        
        # 3. Feed Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # 4. Gated Pooling
        # We compute a global vector via attention-weighted pooling.
        # We learn a query vector to attend to the fused tokens.
        self.pool_query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.pool_k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.pool_v_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Gating mechanism to combine the pooled result with simple GAPs for robustness
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.pool_query, std=0.02)

    def forward(self, feat_a, feat_b):
        # feat_a: (B, C_a, H_a, W_a)
        # feat_b: (B, C_b, H_b, W_b)
        
        B = feat_a.shape[0]
        
        # Resize B to match A's spatial dimensions if necessary, or just flatten both to tokens.
        # To keep it simple and effective, we flatten both to tokens.
        # However, different spatial sizes make the sequence length variable.
        # Let's standardize spatial resolution to 7x7 for both to create a fixed token sequence length.
        # This is a standard technique in vision transformers (ViT) to align multi-scale features.
        
        H_a, W_a = feat_a.shape[2], feat_a.shape[3]
        H_b, W_b = feat_b.shape[2], feat_b.shape[3]
        
        # We will resize B to (H_a, W_a) to have a consistent spatial grid for fusion.
        # This preserves the relative spatial information of B in the grid of A.
        if (H_b, W_b) != (H_a, W_a):
            feat_b = F.interpolate(feat_b, size=(H_a, W_a), mode='bilinear', align_corners=False)
        
        # Flatten to tokens: (B, N, C)
        N = H_a * W_a
        
        tokens_a = feat_a.flatten(2).transpose(1, 2) # (B, N, C_a)
        tokens_b = feat_b.flatten(2).transpose(1, 2) # (B, N, C_b)
        
        # Project to hidden dim
        tokens_a = self.proj_a(tokens_a) # (B, N, D)
        tokens_b = self.proj_b(tokens_b) # (B, N, D)
        
        # Concatenate tokens: [A_tokens, B_tokens]
        # Sequence length becomes 2*N
        tokens = torch.cat([tokens_a, tokens_b], dim=1) # (B, 2N, D)
        
        # Pre-LN
        x = self.ln_attn(tokens)
        
        # Multi-Head Cross-Attention (Self-Attention over the combined sequence)
        # This allows each token to attend to all other tokens (A and B).
        H = self.num_heads
        D = self.hidden_dim
        
        q = self.q_proj(x).view(B, -1, H, D // H).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(B, -1, H, D // H).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, -1, H, D // H).permute(0, 2, 1, 3)
        
        # Scaled Dot Product Attention
        scale = 1.0 / np.sqrt(D // H)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        
        # Dropout on attention weights
        # attn = F.dropout(attn, p=0.1, training=self.training)
        
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(B, -1, D)
        out = self.out_proj(out)
        
        # Residual
        tokens = tokens + out
        
        # FFN
        ffn_out = self.ffn(self.ln_ffn(tokens))
        tokens = tokens + ffn_out
        
        # Now we have fused tokens (B, 2N, D)
        
        # Gated Pooling
        # We compute a global representation.
        # Option 1: Attention Pooling using pool_query
        # Option 2: Global Average Pooling of the fused tokens
        
        # Let's use Attention Pooling for the fused sequence
        # Query is (1, 1, D), Keys/Values are (B, 2N, D)
        k_pool = self.pool_k_proj(tokens) # (B, 2N, D)
        v_pool = self.pool_v_proj(tokens) # (B, 2N, D)
        
        # Expand query to batch size
        q_pool = self.pool_query.expand(B, -1, -1) # (B, 1, D)
        
        # Attention
        attn_pool = (q_pool @ k_pool.transpose(-2, -1)) * (1.0 / np.sqrt(D))
        attn_pool = F.softmax(attn_pool, dim=-1)
        pooled = (attn_pool @ v_pool).squeeze(1) # (B, D)
        
        # Also compute simple GAPs of the original projected tokens for gating
        gap_a = tokens_a.mean(dim=1) # (B, D)
        gap_b = tokens_b.mean(dim=1) # (B, D)
        
        # Gate: combine pooled, gap_a, gap_b
        gate_input = torch.cat([pooled, gap_a, gap_b], dim=1) # (B, 3D)
        gate = self.gate_net(gate_input) # (B, D)
        
        # Final fused vector
        fused = gate * pooled + (1 - gate) * (gap_a + gap_b) / 2
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleTokenFusion"
        self.use_amp = prm.get("use_amp", False)
        self.dropout_prob = float(prm.get('dropout', 0.1)) # Store dropout for later use

        # Backbones: truncate=2 to get spatial features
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
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Hidden dimension for fusion
            # We want to keep parameters low but effective.
            # 512 is a good balance.
            hidden_dim = 512
            
        # Use self.dropout_prob which was set in __init__
        self.fusion = MultiScaleTokenFusion(dim_a, dim_b, hidden_dim=hidden_dim, num_heads=8, dropout=self.dropout_prob).to(self.device)
        self.classifier = nn.Linear(hidden_dim, num_classes).to(self.device)
        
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
        
        fused = self.fusion(feat_a, feat_b)
        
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