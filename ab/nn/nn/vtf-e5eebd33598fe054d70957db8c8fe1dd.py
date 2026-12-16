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
# Net (Enhanced Multi-Pooling SE Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiPool_SE_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3 and B1
        # We use truncate=1 to get the spatial feature maps
        # B3: 1536 channels
        # B1: 1280 channels
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # --- Feature Projections ---
        # To keep parameters low and learning fast, we project B1 down to 512 before pooling
        # B3 is kept at 1536
        self.proj_b = nn.Conv2d(1280, 512, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))

        # --- Dimension Calculation ---
        # B3: GAP(1536) + GMP(1536) + L1(1536) = 4608
        # B1: GAP(512) + GMP(512) + L1(512) = 1536
        # Total Input to SE: 4608 + 1536 = 6144
        
        dim_a = 1536 * 3
        dim_b = 512 * 3
        self.fuse_dim = dim_a + dim_b
        
        reduction = 8
        hidden_dim = self.fuse_dim // reduction
        
        # SE Block: FC1 -> GELU -> FC2 -> Sigmoid
        self.se_fc1 = nn.Linear(self.fuse_dim, hidden_dim)
        self.se_fc2 = nn.Linear(hidden_dim, self.fuse_dim)
        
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
        nn.init.kaiming_uniform_(self.se_fc1.weight, a=np.sqrt(5))
        nn.init.zeros_(self.se_fc1.bias)
        nn.init.kaiming_uniform_(self.se_fc2.weight, a=np.sqrt(5))
        nn.init.zeros_(self.se_fc2.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def _multi_pool(self, x):
        # x is 4D: (B, C, H, W)
        # GAP
        gap = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        # GMP
        gmp = torch.nn.functional.adaptive_max_pool2d(x, (1, 1)).flatten(1)
        # L1 Norm (Mean of absolute values)
        l1 = x.abs().mean(dim=[2, 3])
        
        return torch.cat([gap, gmp, l1], dim=1)

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Backbone A (EfficientNet-B3)
        f_a_spatial = self.backbone_a(x) # (B, 1536, H, W)
        f_a = self._multi_pool(f_a_spatial) # (B, 4608)
        
        # Backbone B (EfficientNet-B1)
        f_b_spatial = self.backbone_b(x) # (B, 1280, H, W)
        # Project down to 512 to balance dimensions and reduce SE size
        f_b_proj = self.proj_b(f_b_spatial) # (B, 512, H, W)
        f_b = self._multi_pool(f_b_proj) # (B, 1536)
        
        # Concat
        fused_input = torch.cat([f_a, f_b], dim=1) # (B, 6144)
        
        # SE Fusion
        h = self.se_fc1(fused_input)
        h = nn.GELU()(h)
        h = self.se_fc2(h)
        h = nn.Sigmoid()(h)
        
        # Recalibrate
        fused = fused_input * h
        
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