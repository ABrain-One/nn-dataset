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
# Lightweight Gated Fusion
# -------------------------------------------------
class GatedFusion(nn.Module):
    def __init__(self, dim_a, dim_b, mid=512, dropout=0.0):
        super().__init__()
        self.mid = mid
        self.proj_a = nn.Linear(dim_a, mid)
        self.proj_b = nn.Linear(dim_b, mid)
        self.act = nn.GELU()
        self.ln1 = nn.LayerNorm(mid)
        self.ln2 = nn.LayerNorm(mid)
        # gate net (Linear, GELU, Linear, Sigmoid)
        self.gate_lin1 = nn.Linear(mid * 2, mid)
        self.gate_lin2 = nn.Linear(mid, mid * 2)
        self.gate_act = nn.Sigmoid()
        # interaction
        self.inter1 = nn.Linear(mid, mid // 2)
        self.inter2 = nn.Linear(mid // 2, mid // 2)
        self.drop = nn.Dropout(dropout)
        # final
        self.fuse_out = nn.Linear(mid * 2 + mid // 2, mid)

        self._init_weights()

    def _init_weights(self):
        # default kaiming for linears
        for m in [self.proj_a, self.proj_b, self.gate_lin1, self.inter1, self.inter2, self.fuse_out]:
            nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        # gate final: zero weight, small bias -> sigmoid(bias) ~ 0.5
        nn.init.zeros_(self.gate_lin2.weight)
        nn.init.zeros_(self.gate_lin2.bias)
        # layernorm default is fine

    def forward(self, feat_a, feat_b):
        a = self.act(self.proj_a(feat_a))
        b = self.act(self.proj_b(feat_b))
        a = self.ln1(a)
        b = self.ln2(b)

        gate = self.gate_act(self.gate_lin2(self.act(self.gate_lin1(torch.cat([a, b], dim=1)))))
        ga = gate[:, :self.mid]
        gb = gate[:, self.mid:]

        a_g = a * ga
        b_g = b * gb

        interaction = self.inter2(self.drop(self.act(self.inter1(a_g + b_g))))
        fused = torch.cat([a_g, b_g, interaction], dim=1)
        return self.fuse_out(fused)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "GatedFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.0))

        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=1).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=1).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        with torch.no_grad():
            fa = self.backbone_a(dummy)
            fb = self.backbone_b(dummy)
            if fa.dim() == 4: fa = adaptive_pool_flatten(fa)
            if fb.dim() == 4: fb = adaptive_pool_flatten(fb)
            dim_a = fa.shape[1]
            dim_b = fb.shape[1]
        self.fusion = GatedFusion(dim_a, dim_b, mid=512, dropout=dropout_prob).to(self.device)
        self.classifier = nn.Linear(512, num_classes).to(self.device)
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
        fa = self.backbone_a(x)
        fb = self.backbone_b(x)
        if fa.dim() == 4: fa = adaptive_pool_flatten(fa)
        if fb.dim() == 4: fb = adaptive_pool_flatten(fb)
        fused = self.fusion(fa, fb)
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