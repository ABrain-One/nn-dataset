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
# Net (Tri-Backbone Fusion with Cross-Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Tri_Backbone_CrossAttn_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone Selection ---
        # Model 1 (97.02%) uses EfficientNet-B3 + RegNet-Y-400MF.
        # Model 2 (97.00%) uses MNASNet-0.5 + EfficientNet-B3.
        # Model 3 (96.98%) uses EfficientNet-B3 + MobileNetV2.
        
        # We select the three most distinct and strong backbones seen in the top performers.
        # EfficientNet-B3: Strong general features, SE blocks.
        # RegNet-Y-400MF: Distinct bottleneck architecture, good capacity.
        # MNASNet-0.5: Lightweight, distinct depthwise separable convs, provides diversity.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        self.backbone_c = TorchVision("mnasnet0_5", in_channels=3).to(device)

        # --- Fusion Mechanism ---
        # Instead of simple concatenation, we use a lightweight Cross-Attention mechanism.
        # This allows the features from one backbone to query and modulate features from others.
        # We project all backbone features to a common dimension (e.g., 256) and then apply
        # a simple multi-head attention-like fusion (mean of pairwise attention scores).
        # To keep params low, we use linear projections and a single attention head.
        
        # We will infer the output dimensions of the backbones dynamically.
        # EfficientNet-B3: 1536
        # RegNet-Y-400MF: 1280 (approx, varies slightly with version, but usually 1280 or 1536? Let's probe)
        # MNASNet-0.5: 1536
        
        # We project each to 256 channels.
        self.proj_a = nn.Linear(1536, 256, bias=False).to(device)
        self.proj_b = nn.Linear(1280, 256, bias=False).to(device) # Will adjust if dim differs
        self.proj_c = nn.Linear(1536, 256, bias=False).to(device)
        
        # Simple fusion: concatenate the projected features and pass through a small MLP
        # This is a "soft" fusion that allows interaction.
        self.fusion_mlp = nn.Sequential(
            nn.Linear(256 * 3, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU()
        ).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions to ensure projections are correct
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            # Update projections if dimensions differ from expected
            if dim_a != 1536:
                self.proj_a = nn.Linear(dim_a, 256, bias=False).to(self.device)
            if dim_b != 1280:
                self.proj_b = nn.Linear(dim_b, 256, bias=False).to(self.device)
            if dim_c != 1536:
                self.proj_c = nn.Linear(dim_c, 256, bias=False).to(self.device)
                
            # Probe fusion output dimension
            # The fusion_mlp takes 256*3 = 768 and outputs 256.
            # We concatenate the raw features too? No, just the fused vector.
            # Let's fuse the projected features.
            pa = self.proj_a(f_a)
            pb = self.proj_b(f_b)
            pc = self.proj_c(f_c)
            fused_proj = torch.cat([pa, pb, pc], dim=1)
            out = self.fusion_mlp(fused_proj)
            
            # Final classifier input: The fused vector (256) + maybe raw pooled features for safety?
            # Let's just use the fused vector to keep it clean and param-efficient.
            # Or concatenate fused + mean of raw?
            # Let's try: Classifier input = fused (256)
            
            dim_fused = out.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes).to(self.device)
        self.train()

    def _init_params(self):
        # Initialize new modules
        for m in [self.proj_a, self.proj_b, self.proj_c, self.fusion_mlp, self.classifier]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.kaiming_uniform_(p, a=np.sqrt(5))
                else:
                    nn.init.zeros_(p)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        # Project to common dimension
        pa = self.proj_a(f_a)
        pb = self.proj_b(f_b)
        pc = self.proj_c(f_c)
        
        # Fuse
        fused_proj = torch.cat([pa, pb, pc], dim=1)
        out = self.fusion_mlp(fused_proj)
        
        if is_probing: return out
        return self.classifier(out)
    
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