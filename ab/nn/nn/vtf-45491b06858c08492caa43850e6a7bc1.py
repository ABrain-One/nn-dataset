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
# Gated Cross-Attention Fusion
# -------------------------------------------------
class GatedCrossAttention(nn.Module):
    """Bidirectional cross-attention with a learned gate (initialized to zero).

    Based on Flamingo's gated cross-attention: the gate starts at zero so the
    module is a no-op at initialization, then opens during training.
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # Projections for query, key, value
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        # Learnable gate scalar, initialized to zero (Flamingo style)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, y):
        """x: query source (B, C, H, W), y: key/value source (B, C, H, W)"""
        B, C, H, W = x.shape
        # Reshape to (B, HW, C)
        x_flat = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        y_flat = y.flatten(2).transpose(1, 2)  # (B, HW, C)

        # Compute Q from x, K and V from y
        Q = self.q_proj(x_flat)  # (B, HW, C)
        K = self.k_proj(y_flat)  # (B, HW, C)
        V = self.v_proj(y_flat)  # (B, HW, C)

        # Multi-head: (B, num_heads, HW, head_dim)
        Q = Q.view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention (manual, no bmm)
        scale = self.head_dim ** 0.5
        attn = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, heads, HW, HW)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, V)  # (B, heads, HW, head_dim)

        # Merge heads
        out = out.transpose(1, 2).reshape(B, H * W, C)
        out = self.out_proj(out)

        # Reshape back to (B, C, H, W)
        out = out.transpose(1, 2).reshape(B, C, H, W)

        # Gated residual: gate * cross_attn + x
        gated = torch.tanh(self.gate) * out + x
        return gated

# -------------------------------------------------
# Net (Gated Cross-Attention Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Gated_CrossAttention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones (spatial feature maps) ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        # Feature dimensions after truncation
        dim_a = 1536  # EfficientNet-B3
        dim_b = 1280  # EfficientNet-B1

        # Project both to a shared dimension for cross-attention
        shared_dim = 512
        self.proj_a = nn.Conv2d(dim_a, shared_dim, kernel_size=1)
        self.proj_b = nn.Conv2d(dim_b, shared_dim, kernel_size=1)

        # Bidirectional gated cross-attention
        self.cross_attn_a_to_b = GatedCrossAttention(shared_dim, num_heads=4)
        self.cross_attn_b_to_a = GatedCrossAttention(shared_dim, num_heads=4)

        # After cross-attention, pool and classify
        # Output dim = 2 * shared_dim
        self.fuse_dim = 2 * shared_dim

        # LayerNorm on fused features for stability
        self.layer_norm = nn.LayerNorm(self.fuse_dim)

        # Initialize
        self._init_params()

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
        # Kaiming init for projections
        nn.init.kaiming_uniform_(self.proj_a.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_a.bias)
        nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_b.bias)
        # Cross-attention projections
        for m in [self.cross_attn_a_to_b, self.cross_attn_b_to_a]:
            nn.init.kaiming_uniform_(m.q_proj.weight, a=np.sqrt(5))
            nn.init.kaiming_uniform_(m.k_proj.weight, a=np.sqrt(5))
            nn.init.kaiming_uniform_(m.v_proj.weight, a=np.sqrt(5))
            nn.init.kaiming_uniform_(m.out_proj.weight, a=np.sqrt(5))
            # Gate is already zero-initialized in GatedCrossAttention

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        # Get spatial feature maps from both backbones
        feat_a = self.backbone_a(x)  # (B, 1536, H, W)
        feat_b = self.backbone_b(x)  # (B, 1280, H, W)

        # Resize to same spatial size if needed
        H, W = feat_a.shape[2], feat_a.shape[3]
        if feat_b.shape[2] != H or feat_b.shape[3] != W:
            feat_b = nn.functional.interpolate(feat_b, size=(H, W), mode='bilinear', align_corners=False)

        # Project to shared dimension
        proj_a = self.proj_a(feat_a)  # (B, 512, H, W)
        proj_b = self.proj_b(feat_b)  # (B, 512, H, W)

        # Bidirectional gated cross-attention
        # A attends to B, B attends to A
        fused_a = self.cross_attn_a_to_b(proj_a, proj_b)  # (B, 512, H, W)
        fused_b = self.cross_attn_b_to_a(proj_b, proj_a)  # (B, 512, H, W)

        # Pool and concatenate
        pooled_a = adaptive_pool_flatten(fused_a)  # (B, 512)
        pooled_b = adaptive_pool_flatten(fused_b)  # (B, 512)

        fused = torch.cat([pooled_a, pooled_b], dim=1)  # (B, 1024)

        # LayerNorm for stability
        fused = self.layer_norm(fused)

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