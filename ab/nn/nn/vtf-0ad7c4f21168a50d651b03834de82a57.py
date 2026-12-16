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
# Net (Dual-Stream Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global/semantic)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Lightweight, different inductive bias)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Fusion Head ---
        # We probe dimensions to build the fusion head dynamically.
        # The head consists of:
        # 1. Spatial Alignment (Interpolate B to match A's spatial size if needed, or just pool)
        # 2. Channel Attention (SE-style) on the concatenated features
        # 3. Classifier
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            out_a = self.backbone_a(dummy)
            # EfficientNet B3 with truncate=1 (removes head) usually outputs 4D features (B, 1536, 7, 7)
            # Or if it's a specific version, it might be 2D. Let's handle both.
            if out_a.dim() == 4:
                # Keep spatial for potential attention? 
                # The model to improve pools A to 1x1. 
                # Let's try keeping spatial for a spatial attention mechanism? 
                # No, let's stick to global features for robustness but add a spatial attention on B.
                # Actually, let's just pool A to 1x1 for the main global stream.
                dim_a = adaptive_pool_flatten(out_a).shape[1]
            else:
                dim_a = out_a.shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            
            # Align B to 14x14 (standard mid-level feature size)
            if out_b.shape[-1] != 14:
                out_b = torch.nn.functional.interpolate(out_b, size=(14, 14), mode='nearest')
            
            dim_b_spatial = out_b.shape[1]
            
            # Build Fusion Head
            # 1. Project B spatial features to a common channel dim (e.g., 128)
            self.b_adapter = nn.Conv2d(dim_b_spatial, 128, kernel_size=1, bias=False)
            
            # 2. Lightweight CNN on B features to extract local patterns (replaces Fractal)
            #    Input: (B, 128, 14, 14)
            #    Output: (B, 64, 7, 7) -> Flatten to 3136
            self.b_refiner = nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            dim_b_fused = 64 * 7 * 7 # 3136
            
            # 3. Channel Attention on the fused vector
            # Total input dim to attention: dim_a + dim_b_fused
            total_dim = dim_a + dim_b_fused
            
            # SE Block: Reduce to total_dim // 16, then expand back
            reduction_dim = max(16, total_dim // 16)
            self.attention = nn.Sequential(
                nn.Linear(total_dim, reduction_dim),
                nn.GELU(),
                nn.Linear(reduction_dim, total_dim),
                nn.Sigmoid()
            )
            
            # 4. Classifier
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.b_adapter, self.b_refiner, self.attention, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            # Initialize classifier bias to zero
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
        
        # 2. Local/Multi-scale features from Backbone B
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        
        # Align spatial size to 14x14
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
            
        # Process B features
        x_b = self.b_adapter(x_b)
        x_b = self.b_refiner(x_b)
        f_b = x_b.flatten(1)
        
        # 3. Fusion
        fused = torch.cat([f_a, f_b], dim=1)
        
        # 4. Channel Attention
        fused = fused * self.attention(fused)
        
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