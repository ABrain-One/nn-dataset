import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        
        layers = []
        for name, module in self.m.named_children():
            if "aux" in name.lower():
                continue
            layers.append(module)
        self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 1 else x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        self.dropout = float(prm.get('dropout', 0.1))
        
        # 1. Backbone A: EfficientNet-B0 (Strong features, ~4M params)
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # 2. Backbone B: RegNetY-400MF (Different architecture, ~1.7M params)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # 3. Backbone C: ResNet18 (Classic, ~11M params)
        self.backbone_c = TorchVision("resnet18", in_channels=3).to(device)

        # 4. Fusion Head
        # Infer dimensions
        self.infer_dimensions(in_shape, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            total_dim = dim_a + dim_b + dim_c
            
            # Fusion MLP
            self.fusion_mlp = nn.Sequential(
                nn.Linear(total_dim, 2048),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(2048, 1024),
                nn.GELU(),
                nn.Dropout(self.dropout)
            )
            self.classifier = nn.Linear(1024, num_classes)
            
            # Initialize classifier
            nn.init.kaiming_normal_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
            
            # Initialize fusion MLP
            for m in self.fusion_mlp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        self.train()

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        
        if is_probing:
            return fused
            
        h = self.fusion_mlp(fused)
        return self.classifier(h)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differentiated learning rates
        # Backbones: Lower LR to preserve pretrained features
        # Fusion/Classifier: Higher LR to learn quickly
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters()) + list(self.backbone_c.parameters())
        head_params = list(self.fusion_mlp.parameters()) + list(self.classifier.parameters())
        
        # Ensure no overlap
        backbone_ids = set(id(p) for p in backbone_params)
        head_params = [p for p in head_params if id(p) not in backbone_ids]
        
        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': lr * 0.1},
                {'params': head_params, 'lr': lr}
            ],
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

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)