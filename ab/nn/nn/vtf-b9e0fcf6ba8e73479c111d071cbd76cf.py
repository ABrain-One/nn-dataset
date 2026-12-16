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
# Net (Dual-Stream with Spatial Attention Gating)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "DualStream_SpatialGate"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (High capacity, strong global semantics)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Different architecture family, good texture/local features)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Head Initialization ---
        self.fusion_head = None
        self.classifier = None
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dropout_prob = float(self.pattern_dropout) if hasattr(self, 'pattern_dropout') else 0.1
        # Fallback to stored dropout if not set in init (though we set it in init)
        if not hasattr(self, 'stored_dropout'):
            self.stored_dropout = 0.1
        dropout_prob = self.stored_dropout

        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            out_a = self.backbone_a(dummy)
            dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            
            # Align B to 14x14
            if out_b.shape[-1] != 14:
                out_b = torch.nn.functional.interpolate(out_b, size=(14, 14), mode='nearest')
            dim_b_spatial = out_b.shape[1]
            
            # --- Build Fusion Head ---
            # 1. Project B to 128 channels
            self.proj_b = nn.Conv2d(dim_b_spatial, 128, kernel_size=1, bias=False)
            
            # 2. Spatial Attention Module for B
            #    Squeeze (GAP) -> Excite (MLP) -> Sigmoid
            #    Input: (B, 128, 14, 14)
            #    Output: (B, 1, 14, 14)
            self.spatial_attn = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(128, 64, kernel_size=1, bias=False),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=1, bias=False),
                nn.Sigmoid()
            )
            
            # 3. Refine B features
            self.refiner_b = nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            # Pool B to global
            dim_b_global = 128
            
            # 4. Gating Fusion
            #    We use a simple gating mechanism that learns to weight A and B based on their features.
            #    Input: [f_a, f_b] -> Gate weights
            total_dim = dim_a + dim_b_global
            
            self.gate = nn.Sequential(
                nn.Linear(total_dim, 64),
                nn.GELU(),
                nn.Linear(64, 2),
                nn.Softmax(dim=1)
            )
            
            # 5. Classifier
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.proj_b, self.spatial_attn, self.refiner_b, self.gate, self.classifier]:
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
        
        # 1. Global features from Backbone A
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Local features from Backbone B
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
        
        # Project and Attend
        x_b = self.proj_b(x_b)
        attn_map = self.spatial_attn(x_b) # (B, 128, 1, 1)
        x_b = x_b * attn_map # (B, 128, 14, 14)
        
        # Refine
        x_b = self.refiner_b(x_b)
        f_b = torch.nn.functional.adaptive_avg_pool2d(x_b, (1, 1)).flatten(1)
        
        # 3. Gating Fusion
        fused_input = torch.cat([f_a, f_b], dim=1)
        weights = self.gate(fused_input) # (B, 2)
        
        f_a_weighted = f_a * weights[:, 0:1]
        f_b_weighted = f_b * weights[:, 1:2]
        
        fused = torch.cat([f_a_weighted, f_b_weighted], dim=1)
        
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