import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper for TorchVision Backbones
# -------------------------------------------------
class TorchVisionBackbone(nn.Module):
    def __init__(self, model_name: str, weights: str = "DEFAULT", in_channels: int = 3, truncate: int = 1):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.model = torchvision.models.__dict__[model_name](pretrained=bool(weights))

        # Unwrap and truncate
        if hasattr(self.model, 'features') and hasattr(self.model, 'classifier'):
            # EfficientNet family
            self.features = self.model.features
            self.head = self.model.classifier
        elif hasattr(self.model, 'stem') and hasattr(self.model, 'blocks'):
            # RegNet family
            self.features = nn.Sequential(self.model.stem, self.model.blocks)
            self.head = self.model.head
        elif hasattr(self.model, 'conv1'):
            # ResNet family
            self.features = nn.Sequential(
                self.model.conv1, self.model.bn1, self.model.relu, self.model.maxpool,
                self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4
            )
            self.head = nn.Sequential(self.model.avgpool, self.model.fc)
        else:
            # Generic fallback
            layers = list(self.model.children())
            self.features = nn.Sequential(*layers[:-truncate] if truncate else layers)
            self.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.adapter(x)
        x = self.features(x)
        return x

# -------------------------------------------------
# Helpers
# -------------------------------------------------
def adaptive_pool_flatten(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    elif x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum', 'batch'}

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_prob = float(prm.get('dropout', 0.2))
        self.batch_size = int(prm.get('batch', 32))
        
        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Backbone A: EfficientNet-B3 (Strong, ~12M params)
        self.backbone_a = TorchVisionBackbone("efficientnet_b3", in_channels=in_ch).to(device)
        
        # Backbone B: RegNetY-1.6GF (Strong, ~17M params)
        # Total ~29M params. Close to limit but safe.
        self.backbone_b = TorchVisionBackbone("regnet_y_1_6gf", in_channels=in_ch).to(device)
        
        # Infer dimensions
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
            
        # Fusion Head with Dropout
        self.head = nn.Sequential(
            nn.Linear(dim_a + dim_b, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(512, num_classes)
        ).to(self.device)
        
        # Initialize head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float()
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        fused = torch.cat([f_a, f_b], dim=1)
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential learning rates: lower for backbones, higher for head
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
        
        # Cosine annealing over 1 epoch
        total_steps = len(train_data) // self.batch_size
        if total_steps == 0:
            total_steps = 1
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=total_steps)
        
        try:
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
                scheduler.step()
                scaler.update()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()