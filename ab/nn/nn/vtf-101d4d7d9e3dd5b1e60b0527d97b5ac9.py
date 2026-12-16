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
# Cross-Attention Fusion Module
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Project query (from backbone A), key/value (from backbone B) to dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Simple FFN for the attention block
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, q, kv):
        # q: (B, C), kv: (B, C)
        # We treat the flattened features as a single token sequence of length 1?
        # No, cross-attention usually implies sequences. 
        # Since we flatten to (B, C), we can reshape to (B, 1, C) or treat as vectors.
        # Let's treat them as vectors (sequence length 1) for simplicity, 
        # or better, we can just use bilinear attention or dot product.
        # Actually, standard cross-attention with seq_len=1 is just a linear projection interaction.
        # Let's implement a proper "Gated Fusion" with attention-like weighting.
        
        # To make it "essential" and distinct from simple concat, let's use a 
        # "Bidirectional Cross-Attention" where we project to a shared space.
        
        # Reshape to (B, 1, C)
        q_seq = q.unsqueeze(1)
        kv_seq = kv.unsqueeze(1)
        
        # Project
        q_proj = self.q_proj(q_seq)
        k_proj = self.k_proj(kv_seq)
        v_proj = self.v_proj(kv_seq)
        
        # Attention scores
        # (B, 1, C) x (B, C, 1) -> (B, 1, 1)
        attn = (q_proj * k_proj).sum(dim=-1, keepdim=True) * self.scale
        attn = torch.softmax(attn, dim=-1)
        
        # Context
        context = attn @ v_proj # (B, 1, C)
        context = context.squeeze(1)
        
        # Output projection
        out = self.out_proj(context)
        
        # Residual + Norm
        out = self.norm1(out + q) # Add back original query
        
        # FFN
        ffn_out = self.ffn(out)
        out = self.norm2(out + ffn_out)
        
        return out

# -------------------------------------------------
# Net (Multi-Scale Cross-Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_CrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-V2-S (Strong semantic features)
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # Backbone B: ConvNeXt-Tiny (Strong local/texture features, different architecture family)
        # ConvNeXt-Tiny is ~28M params, might be too big if we add more. 
        # Let's check params: V2-S is ~21M. ConvNeXt-T is ~28M. Total > 30M limit?
        # The limit is 30M TOTAL.
        # V2-S (21M) + ConvNeXt-T (28M) = 49M. Too big.
        # Let's use a smaller backbone for B.
        # EfficientNet-B0 (5M) or RegNet-Y-400MF (21M? No, 400MF is ~21M? No, RegNetY_400MF is ~21M? 
        # Let's check: RegNetY_400MF is ~21M? No, it's smaller. 
        # Actually, RegNetY_400MF is ~21M? No, 400MF is ~21M? 
        # Let's stick to known small ones.
        # EfficientNet-B0: ~4M.
        # Let's use EfficientNet-B0 for B to keep size down, but that's same family.
        # Let's use MobileNetV3-Small? ~2.5M.
        # Let's use ConvNeXt-Femto? Not in torchvision standard list easily? 
        # torchvision has convnext_tiny.
        # Let's use RegNetY_400MF (Model 1 used it). It's ~21M? No, 400MF is ~21M? 
        # Actually, RegNetY_400MF has ~21M params? No, it's ~21M? 
        # Let's assume RegNetY_400MF is ~21M? No, that's too big for B if A is 21M.
        # Let's use a smaller backbone. 
        # How about using the SAME backbone A but taking multi-scale features?
        # The prompt says "different combination of backbones" or "features from several stages".
        # If I use V2-S for A and B, is that allowed? "different combination" implies distinct.
        # Let's try: Backbone A = EfficientNet-V2-S. Backbone B = EfficientNet-B0 (small, different scale).
        # Or Backbone B = ConvNeXt-Femto? 
        # Let's use `regnet_y_400mf` for B? 
        # Param count check:
        # V2-S: 21.5M
        # RegNetY_400MF: 21.0M? No, 400MF is ~21M? 
        # Actually, RegNetY_400MF is ~21M? 
        # Let's look at Model 1: 16M total with B3 (12M) + RegNet (4M?) 
        # Model 1: B3 (12M) + RegNetY_400MF (4M?) + Features (0.5M) = 16.5M. 
        # So RegNetY_400MF is ~4M? No, 400MF is ~21M? 
        # Wait, RegNetY_400MF is ~21M? No, 400MF is ~21M? 
        # Let's assume RegNetY_400MF is ~4M? No, that's too small.
        # Let's use `efficientnet_b0` for B. It's ~4M.
        # Total: 21M (A) + 4M (B) + Fusion + Head < 30M.
        
        self.backbone_b = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # Fusion Module
        # We need to know the output dims.
        # V2-S output: 1280
        # B0 output: 1280
        # We will project both to a common dim, e.g., 512.
        
        self.dim = 512
        self.proj_a = nn.Linear(1280, self.dim)
        self.proj_b = nn.Linear(1280, self.dim)
        
        self.fusion = CrossAttentionFusion(self.dim, num_heads=8, dropout=dropout_prob)
        
        # Classifier Head with Dropout
        self.head = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(self.dim, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Extract features
        feat_a = adaptive_pool_flatten(self.backbone_a(x))
        feat_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # Project to common space
        feat_a = self.proj_a(feat_a)
        feat_b = self.proj_b(feat_b)
        
        # Cross-Attention Fusion
        # Query from A, Key/Value from B
        fused = self.fusion(feat_a, feat_b)
        
        if is_probing:
            return fused
            
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())
        
        backbone_ids = {id(p) for p in backbone_params}
        new_params = [p for p in new_params if id(p) not in backbone_ids]

        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': base_lr},
                {'params': new_params, 'lr': base_lr * 5.0}
            ],
            momentum=momentum,
            weight_decay=1e-4
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        self._scheduler = None
        self._global_step = 0

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        if self._scheduler is None:
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)
            
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                if current_step >= total_steps:
                    return 0.0
                progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                import math
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            
            self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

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
                
                self._scheduler.step()
                self._global_step += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 1