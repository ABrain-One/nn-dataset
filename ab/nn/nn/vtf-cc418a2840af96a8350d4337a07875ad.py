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
# Components
# -------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ConvStream(nn.Module):
    """
    Lightweight stream to process backbone features.
    Uses 1x1 convs to reduce channels, then 3x3 convs to refine.
    """
    def __init__(self, in_channels, out_channels, dropout_prob):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 128, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        
    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.se(x)
        x = self.drop(x)
        return x

# -------------------------------------------------
# Net (Dual Backbone with SE-Stream and Gated Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_Backbone_SE_Stream_Gated_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))

        # Backbone A: EfficientNet B3 (Strong global features, ~12M params)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNet Y 400MF (Different architecture, ~1.6M params)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Stream for Backbone B: RegNet Y 400MF outputs 440 channels at feature map level
        self.stream_b = ConvStream(440, 128, dropout_prob).to(device)
        
        # Fusion Module: Gated fusion
        # EfficientNet B3 features: 1536
        # Stream B output: 128
        dim_a = 1536
        dim_b = 128
        
        # Project to common space for gated fusion
        self.proj_a = nn.Linear(dim_a, 256)
        self.proj_b = nn.Linear(dim_b, 256)
        
        # Gated fusion: learn a gate to combine the two streams
        self.gate = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.Sigmoid()
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity(),
            nn.Linear(128, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)
        self._init_params()

    def _init_params(self):
        for m in self.stream_b.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        # Initialize gate to output ~0.5 (balanced fusion)
        with torch.no_grad():
            self.gate[-2].bias.fill_(0.0)
        # Initialize classifier with small weights for stability
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Branch A: EfficientNet B3
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Branch B: RegNet Y 400MF -> Stream
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        
        # Ensure spatial size is sufficient for the stream (input 224 -> RegNet features ~14x14)
        # Stream does not reduce spatial size, just channels
        f_b = adaptive_pool_flatten(self.stream_b(x_b))
        
        if is_probing:
            return torch.cat([f_a, f_b], dim=1)

        # 3. Gated Fusion
        # Project to common space
        pa = self.proj_a(f_a)
        pb = self.proj_b(f_b)
        
        # Concatenate for gate computation
        combined = torch.cat([pa, pb], dim=1)
        gate_val = self.gate(combined)
        
        # Gated combination
        fused = gate_val * pa + (1 - gate_val) * pb
        
        return self.classifier(fused)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential Learning Rates
        # Backbone A (B3): Lower LR to preserve strong features
        # Backbone B (RegNet) + Stream: Medium/High LR to adapt
        # Fusion/Classifier: Highest LR to learn mapping quickly
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters()) + list(self.stream_b.parameters())
        params_fusion = list(self.proj_a.parameters()) + list(self.proj_b.parameters()) + \
                        list(self.gate.parameters()) + list(self.classifier.parameters())

        param_groups = [
            {"params": params_a, "lr": lr * 0.1},
            {"params": params_b, "lr": lr},
            {"params": params_fusion, "lr": lr * 5}
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4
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