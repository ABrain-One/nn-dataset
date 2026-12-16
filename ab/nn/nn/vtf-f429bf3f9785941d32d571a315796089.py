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
    def __init__(self, model: str, weights: str = "DEFAULT", truncate: int = 1):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=True)
        
        if truncate > 0:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            if hasattr(self.m, 'head'):
                self.m.head = nn.Identity()
            elif hasattr(self.m, 'fc'):
                self.m.fc = nn.Identity()
            elif hasattr(self.m, 'classifier'):
                self.m.classifier = nn.Identity()

    def forward(self, x):
        return self.m(x)

def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_prob = float(prm.get('dropout', 0.2))
        
        # Backbones
        # EfficientNet-B2: ~9M params, strong features (1408)
        self.backbone_a = TorchVision("efficientnet_b2", truncate=1).to(device)
        
        # RegNetY-0.4GF: ~6M params, different family (320)
        self.backbone_b = TorchVision("regnet_y_400mf", truncate=1).to(device)
        
        # ConvNeXt-Tiny: ~28M params total, but we use features only?
        # ConvNeXt-Tiny features output 768.
        # Total: 9M + 6M + 28M = 43M. Too big.
        # Let's stick to EfficientNet-B2 (9M) + RegNetY-0.4GF (6M) + a small CNN stream.
        
        # Small CNN Stream to capture local features
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.cnn_stream = nn.Sequential(
            nn.Conv2d(C, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Dropout2d(p=self.dropout_prob),
            nn.AdaptiveAvgPool2d((1, 1))
        ).to(device)
        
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
            
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_c = self.cnn_stream(dummy).flatten(1)
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            total_dim = dim_a + dim_b + dim_c
            
        # Fusion Head
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(512, num_classes)
        ).to(self.device)
        
        # Initialize head
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float()
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = self.cnn_stream(x).flatten(1)
        
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential Learning Rates
        # Backbones: lower LR (pretrained)
        # CNN Stream + Head: higher LR (random init)
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.cnn_stream.parameters()) + list(self.classifier.parameters())
        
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
        
        for batch_idx, (inputs, labels) in enumerate(train_iter):
            inputs = inputs.to(self.device).float()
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