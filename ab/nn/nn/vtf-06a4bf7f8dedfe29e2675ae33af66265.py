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
# Net (Gated Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Gated_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # We use truncate=1 to keep the spatial feature maps.
        # EfficientNet-B3 features output: 1536 channels
        # EfficientNet-B1 features output: 1280 channels
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        dim_a = 1536
        dim_b = 1280
        fused_dim = dim_a + dim_b # 2816

        # Gated Fusion Module (SwiGLU style)
        # We project the fused features to a smaller dimension, apply Swish gating,
        # and project back to the original dimension to modulate the features.
        # This allows the network to learn which channels from which backbone are important.
        
        # Reduction ratio 4 for a strong but learnable bottleneck
        hidden_dim = fused_dim // 4
        
        # Two linear layers for the gate mechanism
        self.gate_fc1 = nn.Linear(fused_dim, hidden_dim)
        self.gate_fc2 = nn.Linear(fused_dim, hidden_dim)
        self.out_fc = nn.Linear(hidden_dim, fused_dim)

        # Initialize parameters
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
        nn.init.kaiming_uniform_(self.gate_fc1.weight, a=np.sqrt(5))
        nn.init.zeros_(self.gate_fc1.bias)
        nn.init.kaiming_uniform_(self.gate_fc2.weight, a=np.sqrt(5))
        nn.init.zeros_(self.gate_fc2.bias)
        # Initialize out_fc to zero so the initial gate is identity-like (or neutral)
        # Actually, SwiGLU output is Swish(x1) * x2. If out_fc is zero, gate is zero.
        # Better to initialize out_fc with small weights so it doesn't kill the signal initially.
        nn.init.kaiming_uniform_(self.out_fc.weight, a=np.sqrt(5))
        nn.init.zeros_(self.out_fc.bias)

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
        # Project to hidden dim
        h1 = self.gate_fc1(fused_input)
        h2 = self.gate_fc2(fused_input)
        
        # Swish gating: Swish(h1) * h2
        # F.silu is Swish
        gated = nn.functional.silu(h1) * h2
        
        # Project back to original dimension
        gate = self.out_fc(gated)
        
        # Apply gate to the original fused features
        # This allows the gate to suppress or enhance specific channels
        fused = fused_input * gate
        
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