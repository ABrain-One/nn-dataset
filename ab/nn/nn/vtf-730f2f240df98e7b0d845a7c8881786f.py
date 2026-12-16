import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

# -------------------------------------------------
# Wrapper & Helpers (FIXED)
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
# AMP / Hyperparams (FIXED)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Advanced Fusion: Vector-Level Cross-Attention with Gating
# -------------------------------------------------
class VectorCrossAttentionFusion(nn.Module):
    """
    Fuses two globally pooled feature vectors using:
    1. Projection to a common dimension.
    2. Bidirectional Cross-Attention (single token interaction).
    3. Sigmoid Gating for learned feature selection.
    4. Concatenation of original and fused features.
    
    This design is parameter-efficient and robust for one-epoch training.
    """
    def __init__(self, dim_a, dim_b, dim_out=256, heads=4):
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        
        # 1. Projections to align dimensions
        self.proj_a = nn.Linear(dim_a, dim_out, bias=False)
        self.proj_b = nn.Linear(dim_b, dim_out, bias=False)
        
        # 2. Cross-Attention Components
        # A attends to B
        self.q_a = nn.Linear(dim_out, dim_out, bias=False)
        self.k_b = nn.Linear(dim_out, dim_out, bias=False)
        self.v_b = nn.Linear(dim_out, dim_out, bias=False)
        
        # B attends to A
        self.q_b = nn.Linear(dim_out, dim_out, bias=False)
        self.k_a = nn.Linear(dim_out, dim_out, bias=False)
        self.v_a = nn.Linear(dim_out, dim_out, bias=False)
        
        # Output Projection
        self.out_proj = nn.Linear(dim_out, dim_out, bias=False)
        
        # 3. Gating Mechanism
        # Takes concatenated [a, b] -> (B, 2*D)
        self.gate = nn.Sequential(
            nn.Linear(dim_out * 2, dim_out, bias=False),
            nn.Sigmoid()
        )
        
        # Normalization
        self.ln_a = nn.LayerNorm(dim_out)
        self.ln_b = nn.LayerNorm(dim_out)
        
        self._init_weights()

    def _init_weights(self):
        # Initialize weights to ensure stable start
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Initialize gate bias to 0 so sigmoid(0)=0.5 (balanced start)
        if hasattr(self.gate, '0') and hasattr(self.gate[0], 'bias') and self.gate[0].bias is not None:
            nn.init.zeros_(self.gate[0].bias)

    def _attention(self, q, k, v):
        # q, k, v: (B, D)
        B, D = q.shape
        H_heads = self.heads
        hd = self.head_dim
        
        # Reshape for multi-head
        q = q.reshape(B, H_heads, hd)
        k = k.reshape(B, H_heads, hd)
        v = v.reshape(B, H_heads, hd)
        
        scale = 1.0 / np.sqrt(hd)
        attn = (q @ k.transpose(-2, -1)) * scale # (B, H, 1, 1)
        attn = F.softmax(attn, dim=-1)
        
        # Weighted Sum
        out = attn @ v # (B, H, 1, hd)
        out = out.squeeze(-2) # (B, H, hd)
        out = out.reshape(B, D)
        
        return out

    def forward(self, feat_a, feat_b):
        # feat_a, feat_b: (B, C_a) and (B, C_b)
        
        # 1. Project to common dimension
        a = self.proj_a(feat_a)
        b = self.proj_b(feat_b)
        
        # 2. Cross Attention
        # A attends to B
        qa = self.q_a(a)
        kb = self.k_b(b)
        vb = self.v_b(b)
        attn_1 = self._attention(qa, kb, vb)
        
        # B attends to A
        qb = self.q_b(b)
        ka = self.k_a(a)
        va = self.v_a(a)
        attn_2 = self._attention(qb, ka, va)
        
        # Output Projection + Residual
        out_1 = self.out_proj(attn_1)
        out_2 = self.out_proj(attn_2)
        
        a = a + out_1
        b = b + out_2
        
        # LayerNorm
        a_ln = self.ln_a(a)
        b_ln = self.ln_b(b)
        
        # 3. Gated Fusion
        cat_ab = torch.cat([a_ln, b_ln], dim=1)
        gate = self.gate(cat_ab) # (B, D)
        
        fused = gate * a_ln + (1 - gate) * b_ln
        
        # 4. Concatenate original and fused for richer representation
        # This preserves the direct signal from pretrained backbones
        final_feat = torch.cat([feat_a, feat_b, fused], dim=1)
        
        return final_feat

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "VectorCrossAttentionGated"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=1 to get globally pooled vectors (default behavior)
        # This is the most stable and parameter-efficient approach for one-epoch training.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=1).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=1).to(device)
        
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
            
            # Flatten to vector
            if feat_a.dim() == 4:
                feat_a = feat_a.flatten(1)
            if feat_b.dim() == 4:
                feat_b = feat_b.flatten(1)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Target dimension for fusion
            dim_out = 256
            
        self.fusion = VectorCrossAttentionFusion(dim_a, dim_b, dim_out, heads=4).to(self.device)
        
        # Classifier input: dim_a + dim_b + dim_out (fused)
        dim_final = dim_a + dim_b + dim_out
        self.classifier = nn.Linear(dim_final, num_classes).to(self.device)
        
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
        
        # Flatten to vector
        if feat_a.dim() == 4:
            feat_a = feat_a.flatten(1)
        if feat_b.dim() == 4:
            feat_b = feat_b.flatten(1)
        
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