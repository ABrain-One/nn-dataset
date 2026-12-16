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
# Net (Tri-Stream Gated Fusion with SE-Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "TriStream_Gated_SE"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))
        self.stored_dropout = dropout_prob

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global/semantic, ~12M params)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Lightweight, different inductive bias, ~2M params)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Backbone C: MobileNetV2 (Different depthwise separable conv bias, ~2.2M params)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # --- Dynamic Head Initialization ---
        # We probe dimensions to build the fusion head.
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dropout_prob = self.stored_dropout

        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A: EfficientNet B3
            out_a = self.backbone_a(dummy)
            dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe B: RegNetY 400MF
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            # Interpolate to 14x14 for consistent local feature processing
            if out_b.shape[-1] != 14:
                out_b = torch.nn.functional.interpolate(out_b, size=(14, 14), mode='nearest')
            # Project to 128 channels and pool
            # We build a small refiner here to extract local features from B
            dim_b_spatial = out_b.shape[1]
            # Refiner: 1x1 conv to 128, then GAP
            self.b_refiner = nn.Sequential(
                nn.Conv2d(dim_b_spatial, 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU()
            )
            dim_b = 128 # After GAP
            
            # Probe C: MobileNetV2
            out_c = self.backbone_c(dummy)
            if out_c.dim() == 2:
                out_c = out_c.unsqueeze(-1).unsqueeze(-1)
            # Interpolate to 14x14
            if out_c.shape[-1] != 14:
                out_c = torch.nn.functional.interpolate(out_c, size=(14, 14), mode='nearest')
            dim_c_spatial = out_c.shape[1]
            # Refiner: 1x1 conv to 128, then GAP
            self.c_refiner = nn.Sequential(
                nn.Conv2d(dim_c_spatial, 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU()
            )
            dim_c = 128 # After GAP

            # Total fused dimension
            total_dim = dim_a + dim_b + dim_c
            
            # --- Gating Mechanism ---
            # Learn to weight the three streams
            # Input: [f_a, f_b, f_c] -> Gate weights
            self.gate = nn.Sequential(
                nn.Linear(total_dim, 64),
                nn.GELU(),
                nn.Linear(64, 3),
                nn.Softmax(dim=1)
            )
            
            # --- SE-Attention on Fused Features ---
            # Apply channel attention to the concatenated weighted features
            reduction_dim = max(16, total_dim // 16)
            self.se_attention = nn.Sequential(
                nn.Linear(total_dim, reduction_dim),
                nn.GELU(),
                nn.Linear(reduction_dim, total_dim),
                nn.Sigmoid()
            )
            
            # --- Classifier ---
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.b_refiner, self.c_refiner, self.gate, self.se_attention, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            nn.init.zeros_(self.classifier.bias)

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
        
        # 1. Global features from Backbone A (EfficientNet B3)
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Local features from Backbone B (RegNetY)
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
        x_b = self.b_refiner(x_b)
        f_b = torch.nn.functional.adaptive_avg_pool2d(x_b, (1, 1)).flatten(1)
        
        # 3. Local features from Backbone C (MobileNetV2)
        x_c = self.backbone_c(x)
        if x_c.dim() == 2:
            x_c = x_c.unsqueeze(-1).unsqueeze(-1)
        if x_c.shape[-1] != 14:
            x_c = torch.nn.functional.interpolate(x_c, size=(14, 14), mode='nearest')
        x_c = self.c_refiner(x_c)
        f_c = torch.nn.functional.adaptive_avg_pool2d(x_c, (1, 1)).flatten(1)
        
        # 4. Gated Fusion
        fused_input = torch.cat([f_a, f_b, f_c], dim=1)
        weights = self.gate(fused_input) # (B, 3)
        
        # Apply weights to each stream
        f_a_weighted = f_a * weights[:, 0:1]
        f_b_weighted = f_b * weights[:, 1:2]
        f_c_weighted = f_c * weights[:, 2:3]
        
        # Concatenate weighted streams
        fused = torch.cat([f_a_weighted, f_b_weighted, f_c_weighted], dim=1)
        
        # 5. SE-Attention
        fused = fused * self.se_attention(fused)
        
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