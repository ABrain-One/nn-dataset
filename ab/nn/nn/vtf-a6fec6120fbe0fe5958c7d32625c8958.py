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
# Cross-Attention Module
# -------------------------------------------------
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_linear = nn.Linear(dim, dim, bias=False)
        self.k_linear = nn.Linear(dim, dim, bias=False)
        self.v_linear = nn.Linear(dim, dim, bias=False)
        self.out_linear = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Initialize weights for stability
        nn.init.xavier_uniform_(self.q_linear.weight)
        nn.init.xavier_uniform_(self.k_linear.weight)
        nn.init.xavier_uniform_(self.v_linear.weight)
        nn.init.xavier_uniform_(self.out_linear.weight)

    def forward(self, x_q, x_kv):
        # x_q: [B, N, C] (Query from Backbone A)
        # x_kv: [B, N, C] (Key/Value from Backbone B)
        B, N, C = x_q.shape
        # Ensure x_kv has same N (spatial dims must match)
        
        q = self.q_linear(x_q).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_linear(x_kv).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_linear(x_kv).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Attention: [B, heads, N, N]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        # Output: [B, heads, N, head_dim]
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, N, C)
        
        return self.out_linear(out)

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# -------------------------------------------------
# Net (Cross-Attention Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: Keep spatial features
        # EfficientNet B3: truncate=2 gives 7x7 spatial map. Channels?
        # EfficientNet B1: truncate=2 gives 7x7 spatial map. Channels?
        # We need to know the channel counts to build projections.
        # EfficientNet B3 final conv layer (before head) usually has 1280 channels.
        # EfficientNet B1 final conv layer (before head) usually has 1280 channels.
        # However, the error message showed 1536 for one of them.
        # Let's inspect dynamically or use a safe assumption.
        # Actually, EfficientNet variants have different output channels.
        # B0: 1280, B1: 1280, B2: 1408, B3: 1536, B4: 1792, B5: 2048, B6/B7: 2560.
        # So B3 is 1536, B1 is 1280.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        # Determine channels dynamically by running a dummy forward pass
        # We do this before creating projections
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224).to(device)
            feat_a_dummy = self.backbone_a(dummy)
            feat_b_dummy = self.backbone_b(dummy)
            ch_a = feat_a_dummy.shape[1]
            ch_b = feat_b_dummy.shape[1]
            # Ensure spatial sizes match for attention. 
            # B3 and B1 both typically end at 7x7 for 224 input.
            # If they differ, we interpolate.
            h_a, w_a = feat_a_dummy.shape[2], feat_a_dummy.shape[3]
            h_b, w_b = feat_b_dummy.shape[2], feat_b_dummy.shape[3]
            
            if (h_a, w_a) != (h_b, w_b):
                # Interpolate B to match A's spatial size
                # We'll handle this in forward, but for now assume they are compatible or we resize.
                # EfficientNet B1 and B3 both have 1/32 stride, so 224 -> 7.
                pass

        self.ch_a = ch_a
        self.ch_b = ch_b

        # Project to a common dimension for attention
        # 256 is a good balance
        self.proj_a = nn.Sequential(
            nn.Conv2d(self.ch_a, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        self.proj_b = nn.Sequential(
            nn.Conv2d(self.ch_b, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        # Cross Attention
        # Query from A, Key/Value from B
        self.cross_attn = CrossAttention(dim=256, num_heads=4, dropout=dropout_prob)
        
        # Residual connection and SE block on the fused features
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        self.se_block = SEBlock(256, reduction=8)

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
        # Init new layers
        for m in [self.proj_a, self.proj_b, self.fusion_conv, self.cross_attn, self.classifier]:
            for module in m.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_uniform_(module.weight, a=np.sqrt(5))
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Extract Spatial Features
        feat_a = self.backbone_a(x) # [B, ch_a, H, W]
        feat_b = self.backbone_b(x) # [B, ch_b, H, W]

        # Ensure spatial dimensions match
        if feat_a.shape[2:] != feat_b.shape[2:]:
            feat_b = nn.functional.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)

        # 2. Project to Common Space
        feat_a_proj = self.proj_a(feat_a) # [B, 256, H, W]
        feat_b_proj = self.proj_b(feat_b) # [B, 256, H, W]

        # 3. Cross Attention
        # Flatten spatial dims for attention
        B, C, H, W = feat_a_proj.shape
        N = H * W
        
        # Reshape to [B, N, C]
        q = feat_a_proj.flatten(2).transpose(1, 2) # [B, N, 256]
        kv = feat_b_proj.flatten(2).transpose(1, 2) # [B, N, 256]

        attn_out = self.cross_attn(q, kv) # [B, N, 256]
        
        # Reshape back to [B, C, H, W]
        attn_out = attn_out.transpose(1, 2).reshape(B, C, H, W)
        
        # 4. Fusion: Residual + Conv + SE
        # Combine original A features with Attention output from B
        fused = feat_a_proj + attn_out
        
        # Refine with Conv and SE
        fused = self.fusion_conv(fused)
        fused = self.se_block(fused)
        
        # 5. Pool and Classify
        pooled = adaptive_pool_flatten(fused)
        
        if is_probing: return pooled
        return self.classifier(pooled)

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