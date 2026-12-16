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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Dual-Backbone Fusion with Deep Refinement)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_Backbone_Deep_Refiner"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))

        # Backbone A: EfficientNet B3 (Strong, ~12M params)
        # Backbone B: RegNet Y 400MF (Different architecture, distinct features, ~4-5M params)
        # This combination mirrors the strongest model (97.02%) but we add a deeper,
        # more robust refiner on the RegNet stream to extract better features with the same param budget.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # We will build the refiner dynamically after probing the output channels of backbone_b.
        # RegNet Y 400MF typically outputs 1280 channels.
        # We use a "Deep Refiner" instead of the Fractal units from the model to improve.
        # The model to improve used a Fractal stream on EfficientNet-B1 features (interpolated to 14x14).
        # Here, we apply a deep, residual-style refiner directly to the native feature map of RegNet.
        # This avoids interpolation artifacts and leverages the spatial structure of RegNet features.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            # Use 224x224 for probing to ensure standard feature map sizes
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe Backbone B to get output channels
            x_b_raw = self.backbone_b(dummy)
            if x_b_raw.dim() == 2:
                x_b_raw = x_b_raw.unsqueeze(-1).unsqueeze(-1)
            
            ch_b = x_b_raw.shape[1]
            
            # Build the Deep Refiner for Backbone B
            # Architecture:
            # 1. 1x1 Conv to reduce channels to 256
            # 2. BN + GELU
            # 3. 3x3 Conv (residual-like)
            # 4. BN + GELU
            # 5. 3x3 Conv
            # 6. BN + GELU
            # 7. Dropout
            # 8. AdaptiveAvgPool to flatten
            # This is a "deep" head that can learn to transform the features more effectively than a simple pool.
            
            self.refiner_b = nn.Sequential(
                nn.Conv2d(ch_b, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            ).to(self.device)

            # Probe dimensions for fusion
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1] # 1536 for EffB3
            
            # FIX: Use a batch size of 4 for probing to satisfy BatchNorm requirements
            # BatchNorm requires more than 1 value per channel in training mode.
            # Even though we are in eval() mode, the subsequent training phase will use
            # batch_size 32, but the probe here is just to get dimensions.
            # However, the error occurred in the probe line `f_b_ref = ...`.
            # If the probe input was batch size 1, and the module was in train mode (or if we want to be safe),
            # BatchNorm might complain if it's not in eval mode.
            # We are in eval() mode here (self.eval() is called).
            # Wait, the error trace says "when training".
            # Did `self.eval()` fail to switch the refiner?
            # `self.refiner_b` is a new module added to `self`.
            # `self.eval()` should set all children to eval.
            # Let's ensure the refiner is explicitly in eval mode for the probe.
            self.refiner_b.eval()
            
            # Use a batch size of 4 to be absolutely safe against any residual train mode issues
            # and to ensure BatchNorm statistics are not an issue (though in eval mode they use running stats).
            # The error "Expected more than 1 value per channel when training" implies the module was in TRAIN mode.
            # This can happen if `self.eval()` was called before `self.refiner_b` was fully attached or if
            # some state was cached.
            # Let's just use a batch size of 4 for the probe input to satisfy the "more than 1 value"
            # condition even if it were in train mode (which it shouldn't be, but better safe).
            
            # Create a probe batch of size 4
            probe_batch = torch.zeros(4, C, 224, 224).to(self.device)
            
            # Re-probe backbone_b with the larger batch
            x_b_raw = self.backbone_b(probe_batch)
            if x_b_raw.dim() == 2:
                x_b_raw = x_b_raw.unsqueeze(-1).unsqueeze(-1)
            
            f_b_ref = adaptive_pool_flatten(self.refiner_b(x_b_raw))
            dim_b_ref = f_b_ref.shape[1] # 256

            dim_fused = dim_a + dim_b_ref

        self.classifier = nn.Linear(dim_fused, num_classes)
        self._init_params()
        self.train()

    def _init_params(self):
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
        
        # Stream A: EfficientNet B3 (Direct Pool)
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # Stream B: RegNet Y 400MF (Deep Refiner)
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
            
        # Ensure spatial size is sufficient for 3x3 convs (RegNet outputs are usually 7x7 or larger)
        # If it's too small, we might need to interpolate, but 7x7 is fine.
        f_b_ref = adaptive_pool_flatten(self.refiner_b(x_b))
        
        fused = torch.cat([f_a, f_b_ref], dim=1)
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