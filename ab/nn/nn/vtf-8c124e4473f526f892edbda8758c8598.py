import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Load TorchVision Backbone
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

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_p = float(prm.get('dropout', 0.2))
        
        # Input channels
        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Backbone A: EfficientNet-B3 (~12M params)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=in_ch).to(device)
        
        # Backbone B: RegNetY-400MF (~4M params)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=in_ch).to(device)
        
        # Fusion Head: MLP with Dropout
        # EfficientNet-B3 features: 1536
        # RegNetY-400MF features: 480
        # Total: 2016
        
        # Infer dimensions dynamically to be safe
        self.infer_dimensions(in_shape, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes):
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]
        
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, device=self.device)
            feat_a = adaptive_pool_flatten(self.backbone_a(dummy))
            feat_b = adaptive_pool_flatten(self.backbone_b(dummy))
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            total_dim = dim_a + dim_b
            
        # Build Fusion Head
        # 2-layer MLP with dropout
        self.head = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, num_classes)
        ).to(self.device)
        
        # Initialize weights
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        
        feat_a = adaptive_pool_flatten(self.backbone_a(x))
        feat_b = adaptive_pool_flatten(self.backbone_b(x))
        
        fused = torch.cat([feat_a, feat_b], dim=1)
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential learning rates
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.head.parameters())
        
        backbone_ids = {id(p) for p in backbone_params}
        head_params_filtered = [p for p in head_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': prm['lr'] * 0.1},
            {'params': head_params_filtered, 'lr': prm['lr']}
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # One pass
        for batch_idx, (inputs, labels) in enumerate(train_iter):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast("cuda", enabled=self.use_amp):
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
            
            if not torch.isfinite(loss):
                continue
                
            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            scaler.step(self.optimizer)
            scaler.update()
            
        del train_iter
        gc.collect()