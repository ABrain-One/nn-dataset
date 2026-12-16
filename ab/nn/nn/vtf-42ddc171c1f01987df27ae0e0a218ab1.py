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
    """
    Cross-attention: B3 spatial map provides queries, B1 spatial map provides keys/values.
    Output: fused spatial map (same resolution as B3), channel-dim = out_ch.
    Then SE recalibration on the fused map.
    """
    def __init__(self, ch_a, ch_b, head_dim=256, se_reduction=8):
        super().__init__()
        self.head_dim = head_dim
        # Projections
        self.q_proj = nn.Linear(ch_a, head_dim, bias=False)
        self.k_proj = nn.Linear(ch_b, head_dim, bias=False)
        self.v_proj = nn.Linear(ch_b, head_dim, bias=False)
        self.out_proj = nn.Linear(head_dim, ch_a, bias=False)
        # SE recalibration on fused spatial map (ch_a channels)
        hidden = ch_a // se_reduction
        self.se_fc1 = nn.Linear(ch_a, hidden, bias=False)
        self.se_fc2 = nn.Linear(hidden, ch_a, bias=False)
        # Layer norm for stability
        self.ln = nn.LayerNorm(ch_a)
        self._init()

    def _init(self):
        nn.init.kaiming_uniform_(self.q_proj.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.k_proj.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.v_proj.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.out_proj.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.se_fc1.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.se_fc2.weight, a=np.sqrt(5))

    def forward(self, fa, fb):
        """
        fa: (B, ch_a, H, W) - B3 spatial feature map
        fb: (B, ch_b, H, W) - B1 spatial feature map (resized to same H,W)
        Returns: (B, ch_a) fused pooled vector
        """
        B, C_a, H, W = fa.shape
        # Reshape to (B, HW, C)
        fa_flat = fa.flatten(2).transpose(1, 2)  # (B, HW_a, C_a)
        fb_flat = fb.flatten(2).transpose(1, 2)  # (B, HW_b, C_b)

        # Cross-attention
        Q = self.q_proj(fa_flat)   # (B, HW_a, D)
        K = self.k_proj(fb_flat)   # (B, HW_b, D)
        V = self.v_proj(fb_flat)   # (B, HW_b, D)

        # Scaled dot-product attention
        scale = self.head_dim ** 0.5
        attn = torch.bmm(Q, K.transpose(1, 2)) / scale  # (B, HW_a, HW_b)
        attn = torch.softmax(attn, dim=-1)
        context = torch.bmm(attn, V)  # (B, HW_a, D)
        out = self.out_proj(context)   # (B, HW_a, C_a)

        # Reshape back to spatial
        out_spatial = out.transpose(1, 2).reshape(B, C_a, H, W)

        # SE recalibration on spatial map
        se_in = out_spatial.flatten(2).transpose(1, 2)  # (B, HW, C_a)
        se_h = torch.nn.functional.gelu(self.se_fc1(se_in))
        se_gate = torch.sigmoid(self.se_fc2(se_h))  # (B, HW, C_a)
        recalibrated = out_spatial * se_gate.transpose(1, 2).reshape(B, C_a, H, W)

        # Layer norm
        recal = self.ln(recalibrated.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C_a, H, W)

        # Global average pool
        pooled = torch.nn.functional.adaptive_avg_pool2d(recal, (1, 1)).flatten(1)
        return pooled

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_CrossAttn_SE"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones (truncate=1 to keep spatial feature maps) ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        # B3 final stage: 1536 channels; B1 final stage: 1280 channels
        ch_a = 1536
        ch_b = 1280

        # Cross-attention + SE fusion module
        self.fusion = CrossAttentionFusion(ch_a, ch_b, head_dim=256, se_reduction=8)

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
        fa = self.backbone_a(x)  # (B, 1536, H_a, W_a)
        fb = self.backbone_b(x)  # (B, 1280, H_b, W_b)

        # Ensure both are 4D spatial maps
        if fa.dim() == 2:
            fa = fa.unsqueeze(-1).unsqueeze(-1)
        if fb.dim() == 2:
            fb = fb.unsqueeze(-1).unsqueeze(-1)

        # Resize B1 spatial map to match B3's spatial dimensions
        H, W = fa.shape[2], fa.shape[3]
        if fb.shape[2] != H or fb.shape[3] != W:
            fb = torch.nn.functional.interpolate(fb, size=(H, W), mode='bilinear', align_corners=False)

        # Cross-attention + SE fusion -> pooled vector
        fused = self.fusion(fa, fb)  # (B, 1536)

        if is_probing:
            return fused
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