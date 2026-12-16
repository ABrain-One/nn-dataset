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
    return x.flatten(1) if x.ndim > 4 else x

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Tri_Parallel"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Three distinct, strong backbones for maximum feature diversity
        # EfficientNet B0 (~4M), MobileNetV2 (~2.3M), RegNet Y 400MF (~22M)
        # Total ~28.3M params (fits in 30M limit)
        
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)
        self.backbone_c = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Add a small feature extractor on top of one backbone to mimic the "Fractal" refinement
        # but keep it light to save params.
        # We need to determine the output channels of backbone_c dynamically.
        # RegNet Y 400MF outputs 1280 channels.
        # We will probe the model to get the exact dimension.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe backbone_c to get its output dimension
            x_c = self.backbone_c(dummy)
            if x_c.dim() == 2:
                dim_c = x_c.shape[1]
            else:
                dim_c = adaptive_pool_flatten(x_c).shape[1]
            
            # Probe backbone_a
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            # Probe backbone_b
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]
            
            # Define refiner based on dim_c
            self.refiner = nn.Sequential(
                nn.Conv2d(dim_c, 128, kernel_size=1, bias=False),
                nn.GELU(),
                nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
                nn.GELU(),
                nn.Dropout2d(p=0.1)
            ).to(self.device)
            
            # Now we can compute the fused dimension
            # f_c will be 128 after refiner and pool
            dim_fused = dim_a + dim_b + 128

        self.classifier = nn.Linear(dim_fused, num_classes).to(self.device)
        self.train()

    def _init_params(self):
        for m in self.refiner.modules():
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
        
        # Feature 1: EfficientNet B0
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # Feature 2: MobileNetV2
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # Feature 3: RegNet Y 400MF with refinement
        x_c = self.backbone_c(x)
        if x_c.dim() == 2:
            x_c = x_c.unsqueeze(-1).unsqueeze(-1)
        
        # Apply refiner
        x_c_ref = self.refiner(x_c)
        f_c = adaptive_pool_flatten(x_c_ref)
        
        fused = torch.cat([f_a, f_b, f_c], dim=1)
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