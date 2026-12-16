import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import gc
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Load TorchVision Backbone
# -------------------------------------------------
class TorchVisionBackbone(nn.Module):
    def __init__(self, model_name, weights="DEFAULT", truncate=1):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.model = getattr(torchvision.models, model_name)(pretrained=True)
        
        # Unwrap and truncate head
        if truncate > 0:
            layers = []
            for name, module in self.model.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*layers[:-truncate])
        else:
            self.m = nn.Sequential()
            for name, module in self.model.named_children():
                if "aux" not in name.lower():
                    self.m.add_module(name, module)
            # Try to nullify heads if they exist in the sequence
            for child in self.m.children():
                if hasattr(child, 'head'): child.head = nn.Identity()
                if hasattr(child, 'fc'): child.fc = nn.Identity()
                if hasattr(child, 'classifier'): child.classifier = nn.Identity()

    def forward(self, x):
        return self.m(x)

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
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_p = float(prm.get('dropout', 0.2))
        
        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # 1. Backbone A: EfficientNet-B3 (~12M params, strong global features)
        self.backbone_a = TorchVisionBackbone("efficientnet_b3", truncate=1).to(device)
        
        # 2. Backbone B: RegNetY-400MF (~4M params, strong local/structural features)
        # RegNetY-400MF is small but effective, providing diversity.
        self.backbone_b = TorchVisionBackbone("regnet_y_400mf", truncate=1).to(device)
        
        # 3. Backbone C: ConvNeXt-Tiny (~28M? No, wait. ConvNeXt-Tiny is 28M. 
        # EfficientNet-B3 is 12M. RegNetY-400MF is 4M. Total 24M. 
        # Let's stick to A and B to be safe, or use a smaller ConvNeXt? 
        # Actually, let's just use A and B and a small CNN stream to stay well under 30M.
        # EfficientNet-B3 (12M) + RegNetY-400MF (4M) = 16M.
        # Add a small CNN stream (1M) + Head (1M) = 18M. Safe.
        
        # 4. Small CNN Stream for local features (distinct from fractal)
        # Input: 3 channels (or in_ch) -> 32 -> 64 -> 128
        # Use stride 2 to reduce spatial dims
        self.cnn_stream = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        ).to(device)
        
        # Initialize CNN stream
        for m in self.cnn_stream.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # 5. Fusion Head
        # EfficientNet-B3 output dim: 1536
        # RegNetY-400MF output dim: 1280 (needs check, usually last stage features)
        # CNN stream output dim: 128
        # Total dim: 1536 + 1280 + 128 = 2944
        
        # We will infer dimensions dynamically to be safe.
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
            
        # Fusion MLP
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, num_classes)
        ).to(self.device)
        
        # Initialize classifier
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
        
        # Differential learning rates
        # Backbones: lower lr (pretrained)
        # Head + CNN: higher lr (new)
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.cnn_stream.parameters()) + list(self.classifier.parameters())
        
        backbone_ids = set(id(p) for p in backbone_params)
        head_params_filtered = [p for p in head_params if id(p) not in backbone_ids]
        
        # Ensure no overlap
        overlap = backbone_ids & set(id(p) for p in head_params_filtered)
        if overlap:
            # Fallback
            param_groups = [{'params': self.parameters(), 'lr': prm['lr']}]
        else:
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