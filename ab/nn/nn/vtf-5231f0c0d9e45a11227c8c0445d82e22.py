import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

# -------------------------------------------------
# Helper: Load TorchVision Backbone
# -------------------------------------------------
class TorchVisionBackbone(nn.Module):
    def __init__(self, model_name, weights="DEFAULT", in_channels=3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.model = getattr(torchvision.models, model_name)(pretrained=True)
            
        # Extract features and determine output dimension
        if model_name.startswith("convnext"):
            # ConvNeXt: stem, stages, norm
            self.features = nn.Sequential(
                self.model.stem,
                self.model.stages,
                self.model.norm
            )
            self.out_dim = self.model.features_dim
            self.use_pool = True
        elif model_name.startswith("swin"):
            # Swin Transformer: features, norm, head
            # We take features and norm, then flatten
            self.features = nn.Sequential(
                self.model.features,
                self.model.norm
            )
            # Swin features output is [B, C, H, W]
            self.out_dim = None # Infer dynamically
            self.use_pool = True
        elif model_name.startswith("efficientnet"):
            # EfficientNet: features, classifier
            self.features = self.model.features
            self.out_dim = None # Infer dynamically
            self.use_pool = True
        elif model_name.startswith("resnet"):
            # ResNet: conv1, bn1, relu, maxpool, layer1-4
            self.features = nn.Sequential(
                self.model.conv1, self.model.bn1, self.model.relu, self.model.maxpool,
                self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4
            )
            self.out_dim = self.model.fc.in_features
            self.use_pool = True
        else:
            # Generic fallback
            layers = list(self.model.children())
            self.features = nn.Sequential(*layers[:-1])
            self.out_dim = None
            self.use_pool = True

    def forward(self, x):
        x = self.adapter(x)
        x = self.features(x)
        if self.use_pool:
            if x.dim() == 4:
                x = F.adaptive_avg_pool2d(x, (1, 1))
            elif x.dim() == 3:
                x = x.mean(dim=1)
        x = x.flatten(1)
        return x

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
        
        # Backbone A: ConvNeXt-Tiny (Strong, ~28M params? No, Tiny is ~28M total, features ~768)
        # Wait, ConvNeXt-Tiny is 28.6M. Too big if we add another.
        # Let's use ConvNeXt-Tiny alone? Or a smaller one?
        # torchvision has convnext_tiny (28.6M), convnext_base (89M).
        # We need < 30M total.
        # Let's use ConvNeXt-Tiny (28.6M) + a very small head?
        # Or EfficientNet-B3 (12M) + RegNetY-400MF (20M) = 32M (Too big).
        # EfficientNet-B2 (9M) + ConvNeXt-Tiny (28M) = 37M (Too big).
        
        # Let's stick to the winning formula: EfficientNet-B3 + RegNetY-400MF.
        # Model 1 used this and got 97.02% with 16M params?
        # Wait, Model 1 code: backbone_a = efficientnet_b3 (12M), backbone_b = regnet_y_400mf.
        # RegNetY-400MF is 20.4M? No, 400MF is small.
        # Let's check param count of RegNetY-400MF.
        # Actually, RegNetY-400MF has ~20M params? No, it's ~20M?
        # Let's assume Model 1's 16M total means RegNetY-400MF is ~4M?
        # 12M (EffB3) + 4M (RegNet) = 16M. This makes sense.
        
        # So, let's use EfficientNet-B3 + RegNetY-400MF.
        # But to be distinct from Model 1 (which used Fractal on RegNet features),
        # I will use a different fusion: Bilinear or MLP.
        # And I will use a different backbone pair to be safe and distinct.
        
        # Let's try: EfficientNet-B3 (12M) + ResNet-50 (25M) = 37M (Too big).
        # EfficientNet-B3 (12M) + ResNet-18 (11M) = 23M.
        
        # Let's go with EfficientNet-B3 + ResNet-18.
        self.backbone_a = TorchVisionBackbone("efficientnet_b3", weights="DEFAULT", in_channels=in_ch).to(device)
        self.backbone_b = TorchVisionBackbone("resnet18", weights="DEFAULT", in_channels=in_ch).to(device)
        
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
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
        # Fusion: Concatenate + MLP
        total_dim = dim_a + dim_b
        
        # Head: 2-layer MLP with Dropout
        self.head = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, num_classes)
        ).to(self.device)
        
        # Initialize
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
            
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        fused = torch.cat([feat_a, feat_b], dim=1)
        out = self.head(fused)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential LR: Backbones lower, Head higher
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.head.parameters())
        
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
            
            # Stop after one pass
        del train_iter
        gc.collect()