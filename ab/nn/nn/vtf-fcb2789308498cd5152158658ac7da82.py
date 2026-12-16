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
# SwiGLU Fusion Block
# -------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        # Standard SwiGLU uses 2 projections of size (in -> hidden)
        # To save parameters (since we have a tight budget), we project to hidden_dim
        self.w1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, out_dim, bias=False)
        
    def forward(self, x):
        # Gate: SiLU(x * w1)
        # Value: x * w2
        # Output: Gate * Value * w3
        gate = nn.functional.silu(self.w1(x))
        value = self.w2(x)
        return self.w3(gate * value)

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_SwiGLU_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3: outputs 1536 channels
        # EfficientNet-B1: outputs 1280 channels
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        dim_a = 1536
        dim_b = 1280
        fused_dim = dim_a + dim_b # 2816

        # SwiGLU Fusion
        # We want to project the fused vector (2816) into a hidden space and back to 2816 (or smaller?)
        # The classifier takes the output of the fusion.
        # Let's keep the output dimension as fused_dim to preserve info, or reduce it?
        # The record had 20M params. Backbones are ~15M. We have ~5M budget.
        # SwiGLU params: in*hidden * 2 + hidden*out.
        # If hidden = 1024: 2816*1024*2 + 1024*2816 = 5.7M + 2.9M = 8.6M. Total ~23.6M. OK.
        # If hidden = 512: 2816*512*2 + 512*2816 = 2.9M + 1.4M = 4.3M. Total ~19.3M. Safer.
        
        self.hidden_dim = 512
        
        self.fusion = SwiGLU(fused_dim, self.hidden_dim, fused_dim)
        
        # Add a small residual connection or just use the output?
        # SwiGLU is non-linear. We can add a skip connection to help training stability.
        # But SwiGLU output is fused_dim. Input is fused_dim.
        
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
        # Kaiming init for linear layers in SwiGLU
        for name, p in self.fusion.named_parameters():
            if 'weight' in name:
                nn.init.kaiming_uniform_(p, a=np.sqrt(5))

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
        
        # SwiGLU Fusion
        # Note: SwiGLU is often used as a replacement for FFN. Here we use it as a feature transformer.
        # We add a residual connection to ensure the gradient flows back easily to the backbones in the first epoch.
        fused_out = self.fusion(fused_input)
        
        # Residual: The fusion learns the "correction" or "enhancement".
        # Since SwiGLU output dim == input dim, we can add.
        # However, SwiGLU is not necessarily an identity map at init.
        # Let's just use the output. The classifier is linear.
        
        if is_probing: return fused_out
        return self.classifier(fused_out)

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