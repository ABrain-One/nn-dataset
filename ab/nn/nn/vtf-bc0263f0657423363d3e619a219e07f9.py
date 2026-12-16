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
# Net (Dual Backbone + Dual Refiner)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_Backbone_Dual_Refiner"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone Selection ---
        # Model 1 (97.02%) uses EfficientNet-B3 + RegNet-Y-400MF.
        # Model 2 (97.00%) uses MNASNet-0.5 + EfficientNet-B3.
        # Model 3 (96.98%) uses EfficientNet-B3 + MobileNet-V2.
        # The model to improve (96.81%) uses EfficientNet-B3 + EfficientNet-B1 (weak diversity).
        
        # We select the two strongest, most distinct backbones from the top models:
        # 1. EfficientNet-B3: Strong, deep, SE blocks.
        # 2. RegNet-Y-400MF: Different bottleneck structure, good capacity.
        # This combination provides high diversity and strong features.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Refiner Streams ---
        # We apply a lightweight refiner to the output of EACH backbone.
        # This provides a "tuned" view of both backbones' features.
        # The refiners use 1x1 conv to reduce channels, then 3x3 conv for spatial refinement.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        # Move the entire module to the target device to ensure all submodules (backbones, refiners) are on the same device
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        # Use a dummy tensor on the correct device
        dummy = torch.zeros(1, C, 224, 224).to(self.device)
        
        with torch.no_grad():
            # Probe backbone_a (EfficientNet B3) to get its output shape
            x_a = self.backbone_a(dummy)
            if x_a.dim() == 2:
                x_a = x_a.unsqueeze(-1).unsqueeze(-1)
            if x_a.dim() == 4:
                ch_a = x_a.shape[1]
                h_a, w_a = x_a.shape[2], x_a.shape[3]
            else:
                ch_a = 1536 # Fallback
                h_a, w_a = 7, 7

            # Probe backbone_b (RegNet Y 400MF) to get its output shape
            x_b = self.backbone_b(dummy)
            if x_b.dim() == 2:
                x_b = x_b.unsqueeze(-1).unsqueeze(-1)
            if x_b.dim() == 4:
                ch_b = x_b.shape[1]
                h_b, w_b = x_b.shape[2], x_b.shape[3]
            else:
                ch_b = 1280 # Fallback
                h_b, w_b = 7, 7

            # Build Refiner A for Backbone A
            self.refiner_a = nn.Sequential()
            if h_a < 2 or w_a < 2:
                self.refiner_a.add_module("interp_a", nn.Upsample(size=(2, 2), mode='nearest'))
            self.refiner_a.add_module("conv1_a", nn.Conv2d(ch_a, 128, kernel_size=1, bias=False))
            self.refiner_a.add_module("bn1_a", nn.BatchNorm2d(128))
            self.refiner_a.add_module("act1_a", nn.GELU())
            self.refiner_a.add_module("conv2_a", nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False))
            self.refiner_a.add_module("bn2_a", nn.BatchNorm2d(128))
            self.refiner_a.add_module("act2_a", nn.GELU())
            self.refiner_a.add_module("drop_a", nn.Dropout2d(p=dropout_prob))
            self.refiner_a.add_module("pool_a", nn.AdaptiveAvgPool2d((1, 1)))

            # Build Refiner B for Backbone B
            self.refiner_b = nn.Sequential()
            if h_b < 2 or w_b < 2:
                self.refiner_b.add_module("interp_b", nn.Upsample(size=(2, 2), mode='nearest'))
            self.refiner_b.add_module("conv1_b", nn.Conv2d(ch_b, 128, kernel_size=1, bias=False))
            self.refiner_b.add_module("bn1_b", nn.BatchNorm2d(128))
            self.refiner_b.add_module("act1_b", nn.GELU())
            self.refiner_b.add_module("conv2_b", nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False))
            self.refiner_b.add_module("bn2_b", nn.BatchNorm2d(128))
            self.refiner_b.add_module("act2_b", nn.GELU())
            self.refiner_b.add_module("drop_b", nn.Dropout2d(p=dropout_prob))
            self.refiner_b.add_module("pool_b", nn.AdaptiveAvgPool2d((1, 1)))
            
            # CRITICAL FIX: Move the newly created refiners to the target device
            # This ensures that when forward pass happens, weights and inputs are on the same device
            self.refiner_a = self.refiner_a.to(self.device)
            self.refiner_b = self.refiner_b.to(self.device)

            # Probe dimensions for fusion
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            x_a_ref = self.refiner_a(x_a)
            f_a_ref = adaptive_pool_flatten(x_a_ref)
            dim_a_ref = f_a_ref.shape[1]

            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]

            x_b_ref = self.refiner_b(x_b)
            f_b_ref = adaptive_pool_flatten(x_b_ref)
            dim_b_ref = f_b_ref.shape[1]

            dim_fused = dim_a + dim_a_ref + dim_b + dim_b_ref

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.classifier = self.classifier.to(self.device)
        self._init_params()
        self.train()

    def _init_params(self):
        for m in self.refiner_a.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        for m in self.refiner_b.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Stream 1: EfficientNet B3
        x_a = self.backbone_a(x)
        if x_a.dim() == 2:
            x_a = x_a.unsqueeze(-1).unsqueeze(-1)
        f_a = adaptive_pool_flatten(x_a)
        x_a_ref = self.refiner_a(x_a)
        f_a_ref = adaptive_pool_flatten(x_a_ref)

        # Stream 2: RegNet Y 400MF
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        f_b = adaptive_pool_flatten(x_b)
        x_b_ref = self.refiner_b(x_b)
        f_b_ref = adaptive_pool_flatten(x_b_ref)

        fused = torch.cat([f_a, f_a_ref, f_b, f_b_ref], dim=1)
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