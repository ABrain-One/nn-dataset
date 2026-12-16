import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Adaptive Pool Flatten
# -------------------------------------------------
def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

# -------------------------------------------------
# Wrapper for TorchVision Backbones
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model_name, weights="DEFAULT", truncate=1, in_channels=3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Load model
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model_name](pretrained=bool(weights))
        
        # Unwrap and truncate
        if truncate > 0:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*layers[:-truncate])
        else:
            self.m = nn.Sequential()
            for name, module in self.m.named_children():
                if "aux" not in name.lower():
                    self.m.add_module(name, module)
            # Remove head if present
            if hasattr(self.m, 'head'):
                self.m.head = nn.Identity()
            elif hasattr(self.m, 'fc'):
                self.m.fc = nn.Identity()
            elif hasattr(self.m, 'classifier'):
                self.m.classifier = nn.Identity()

    def forward(self, x):
        x = self.adapter(x)
        return self.m(x)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.dropout_prob = float(prm.get('dropout', 0.2))
        self.use_amp = True  # Enable AMP for stability and speed
        
        # Input channels
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # 1. Backbone A: EfficientNet-B3 (Strong, ~12M params)
        self.backbone_a = TorchVision("efficientnet_b3", truncate=1).to(device)
        
        # 2. Backbone B: ConvNeXt-Tiny (Strong, ~28M params? No, ConvNeXt-Tiny is ~28M total, features ~768)
        # Let's check param counts.
        # EfficientNet-B3: ~12M
        # ConvNeXt-Tiny: ~28M. Total 40M > 30M.
        # Let's use ResNet-50 (~25M) + EfficientNet-B0 (~6M) = 31M. Close.
        # Let's use ResNet-34 (~21M) + EfficientNet-B0 (~6M) = 27M.
        # Or just EfficientNet-B3 + a small custom CNN stream.
        
        # Let's stick to the pattern of the strongest models:
        # Model 1: EfficientNet-B3 + RegNet-Y-400MF + Fractal CNN.
        # Model 2: MnasNet0_5 + EfficientNet-B3 + Fractal CNN.
        
        # I will design a model that uses:
        # 1. EfficientNet-B2 (Lighter than B3, ~9M)
        # 2. ResNet-50 (Strong, ~25M) -> Total 34M. Too big.
        # 3. EfficientNet-B3 (12M) + ResNet-18 (11M) = 23M. Good.
        
        # Let's use EfficientNet-B3 and ResNet-18.
        self.backbone_b = TorchVision("resnet18", truncate=1).to(device)
        
        # 3. Custom CNN Stream (Lightweight, distinct from Fractal)
        # Simple 2-layer CNN to extract local features
        self.cnn_stream = nn.Sequential(
            nn.Conv2d(C, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        ).to(device)
        
        # 4. Fusion Head
        # EfficientNet-B3 features: 1536
        # ResNet-18 features: 512
        # CNN Stream: 128
        # Total: 1536 + 512 + 128 = 2176
        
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
            f_c = self.cnn_stream(dummy)
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            total_dim = dim_a + dim_b + dim_c
            
        # Classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(512, num_classes)
        ).to(self.device)
        self.train()

    def forward(self, x):
        x = x.to(self.device).float()
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = self.cnn_stream(x)
        
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential learning rates
        # Backbones: lower lr
        # Head/CNN: higher lr
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.cnn_stream.parameters()) + list(self.classifier.parameters())
        
        # Ensure no overlap
        backbone_ids = set(id(p) for p in backbone_params)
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
            
            # Gradient clipping
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            
            scaler.step(self.optimizer)
            scaler.update()
            
            # Stop after one pass (iter will exhaust)
        
        del train_iter
        gc.collect()