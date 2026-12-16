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
# Fusion Module: Cross-Attention with Gating
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=256, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        # Projections for Query (from A), Key/Value (from B)
        # We assume inputs are already projected to 'dim' channels
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        
        # Layer Norms
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        
        # Gating to blend original A features with attention output
        # Initialized to 0 so the network starts with identity (A features)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x_a, x_b):
        # x_a, x_b: (B, C, H, W)
        B, C, H, W = x_a.shape
        
        # Flatten spatial dims: (B, H*W, C)
        fa = x_a.flatten(2).transpose(1, 2)
        fb = x_b.flatten(2).transpose(1, 2)
        
        # Normalize
        fa = self.norm_q(fa)
        fb = self.norm_kv(fb)
        
        # Project
        q = self.q_proj(fa)
        k = self.k_proj(fb)
        v = self.v_proj(fb)
        
        # Split heads: (B, num_heads, H*W, head_dim)
        q = q.view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        
        # Merge heads: (B, H*W, C)
        out = out.transpose(1, 2).reshape(B, H * W, self.dim)
        out = self.out_proj(out)
        
        # Reshape back to spatial: (B, C, H, W)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        
        # Gated Residual: y = x_a + gate * out
        # Note: x_a is the original input to the fusion block (projected A)
        fused = x_a + self.gate * out
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttn_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # truncate=2 keeps the spatial feature map (before the final Squeeze/Pool and Linear)
        # For EfficientNet, the final layer is the classifier head.
        # EfficientNet structure: features -> avgpool -> dropout -> classifier
        # If we truncate=1, we get the pooled vector (1x1).
        # If we truncate=2, we get the feature map (HxW).
        # Let's verify: 
        # torchvision EfficientNet usually has:
        # self.features (Conv layers)
        # self.avgpool
        # self.classifier
        # If we take layers[:-1], we get features + avgpool -> 1x1 vector.
        # If we take layers[:-2], we get features -> HxW map.
        
        # However, the record used truncate=1 (default) for B3 (pooled) and truncate=1 for B1 (pooled then resized? No, record code:
        # "B1's pooled output is resized to 14x14" -> This implies B1 output was 1x1? 
        # Wait, the record code says: `x_bf = self.backbone_b(x)` ... `if x_bf.shape[-1] < 14: interpolate`.
        # If B1 is truncated=1, it outputs a vector (B, C). The record code handles `x_bf.dim() == 2` by unsqueezing to (B, C, 1, 1) then interpolating.
        # So the record effectively used **pooled** features from both, but resized B1's 1x1 to 14x14 (which is just tiling the vector) and then passed through convs.
        
        # My design: Use **Spatial** features from both.
        # B3 (truncate=2): Output is (B, 1280, 14, 14) for 224 input? 
        # EfficientNet-B3 with 224x224 input:
        # Stem: 224 -> 112
        # Stage 1: 112 -> 56
        # Stage 2: 56 -> 28
        # Stage 3: 28 -> 14
        # Stage 4: 14 -> 7
        # Stage 5: 7 -> 7 (or 4 depending on version)
        # Actually, standard EfficientNet-B3 ends with 7x7 features before avgpool.
        # Let's check B1: Ends with 7x7 features before avgpool.
        
        # So both B3 and B1 (with truncate=2) will output 7x7 feature maps.
        # We can fuse them directly at 7x7.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        # We need to know the channel counts dynamically or hardcode if stable.
        # EfficientNet-B3 final feature channels: 1280
        # EfficientNet-B1 final feature channels: 640
        # But to be safe, we can use a dummy forward pass to determine dimensions,
        # or we can use adaptive convs? No, convs need fixed in_channels.
        # Since we are using specific models, we can hardcode the expected channels
        # or probe them in `infer_dimensions_dynamically` and build the projections there.
        
        # Strategy: Probe the backbones first to get channel counts.
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        # Probe backbones to get feature map shapes
        with torch.no_grad():
            C_in = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C_in, 224, 224).to(self.device)
            
            fa = self.backbone_a(dummy)
            fb = self.backbone_b(dummy)
            
            # fa: (1, C_a, H_a, W_a)
            # fb: (1, C_b, H_b, W_b)
            
            C_a, H_a, W_a = fa.shape[1], fa.shape[2], fa.shape[3]
            C_b, H_b, W_b = fb.shape[1], fb.shape[2], fb.shape[3]
            
            # Resize fb to match fa's spatial dimensions
            if (H_b, W_b) != (H_a, W_a):
                fb_resized = nn.functional.interpolate(fb, size=(H_a, W_a), mode='bilinear', align_corners=False)
                H_b, W_b = H_a, W_a
            else:
                fb_resized = fb
            
            # Define Projections
            # Project both to a common dimension, e.g., 256
            fusion_dim = 256
            
            self.proj_a = nn.Conv2d(C_a, fusion_dim, kernel_size=1, bias=False).to(self.device)
            self.proj_b = nn.Conv2d(C_b, fusion_dim, kernel_size=1, bias=False).to(self.device)
            
            # Initialize projections with Kaiming
            nn.init.kaiming_uniform_(self.proj_a.weight, a=np.sqrt(5))
            nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))
            
            # Fusion Module
            self.fusion = CrossAttentionFusion(dim=fusion_dim, num_heads=8).to(self.device)
            
            # Pooling
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            
            # Classifier
            self.classifier = nn.Linear(fusion_dim, num_classes).to(self.device)
            
            # Initialize classifier
            nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
            nn.init.zeros_(self.classifier.bias)

        self.train()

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
        fa = self.backbone_a(x) # (B, C_a, H, W)
        fb = self.backbone_b(x) # (B, C_b, H_b, W_b)
        
        # Resize fb to match fa's spatial dimensions
        if fa.shape[-2:] != fb.shape[-2:]:
            fb = nn.functional.interpolate(fb, size=fa.shape[-2:], mode='bilinear', align_corners=False)
        
        # Project to fusion dimension
        fa_proj = self.proj_a(fa)
        fb_proj = self.proj_b(fb)
        
        # Fuse using Cross Attention
        fused_map = self.fusion(fa_proj, fb_proj)
        
        # Pool
        fused_feat = self.pool(fused_map).flatten(1)
        
        if is_probing:
            return fused_feat
            
        return self.classifier(fused_feat)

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