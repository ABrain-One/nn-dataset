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
    def __init__(self, model_name, weights="DEFAULT"):
        super().__init__()
        # Use get_model if available (newer torchvision), else direct class
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights=weights)
        else:
            # Fallback for older versions
            self.model = getattr(torchvision.models, model_name)(pretrained=True)
        
        # Remove the final classification head (fc) to get features
        # EfficientNet has 'features' and 'classifier'
        # ResNet has 'conv1'...'avgpool' and 'fc'
        # We want everything except the final classifier
        
        if model_name.startswith("efficientnet"):
            # EfficientNet: features -> classifier
            self.features = self.model.features
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Identity()
            # We will use features + avgpool
            self.use_efficientnet = True
        elif model_name.startswith("resnet"):
            # ResNet: conv1, bn1, relu, maxpool, layer1..4, avgpool, fc
            # We want up to avgpool
            self.features = nn.Sequential(
                self.model.conv1, self.model.bn1, self.model.relu, self.model.maxpool,
                self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4
            )
            self.avgpool = self.model.avgpool
            self.head = nn.Identity()
            self.use_efficientnet = False
        elif model_name.startswith("convnext"):
            # ConvNeXt: stem, stages, norm, head
            # features = stem + stages + norm
            self.features = nn.Sequential(
                self.model.stem, self.model.stages, self.model.norm
            )
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Identity()
            self.use_efficientnet = False
        else:
            # Generic fallback: remove last module
            layers = list(self.model.children())
            self.features = nn.Sequential(*layers[:-1])
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Identity()
            self.use_efficientnet = False

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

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
        self.dropout_p = float(prm.get('dropout', 0.1))
        
        # Input channels
        in_ch = in_shape[0] if len(in_shape) == 4 else 3
        
        # 1. EfficientNet-B2 (Strong backbone, ~9M params)
        self.backbone_eff = TorchVisionBackbone("efficientnet_b2", weights="DEFAULT").to(device)
        # EfficientNet-B2 features output 1408 channels
        
        # 2. ConvNeXt-Tiny (Strong backbone, ~28M params total, features ~768)
        # Wait, ConvNeXt-Tiny is ~28M. EfficientNet-B2 is ~9M. Total ~37M > 30M.
        # Let's use ConvNeXt-Base? No, too big.
        # Let's use ResNet-50 (25M) + EfficientNet-B0 (6M) = 31M. Still close.
        # Let's use ResNet-34 (21M) + EfficientNet-B0 (6M) = 27M.
        # Or just use a single strong backbone with a complex head?
        # The prompt says "strongest CIFAR-10 image classifiers... built on torchvision backbones".
        # Let's try ResNet-50 (25.5M) + a small auxiliary head.
        # Or EfficientNet-B3 (12M) + ResNet-18 (11M) = 23M.
        
        # Let's go with EfficientNet-B3 (11.9M) + ResNet-18 (11.7M) = 23.6M.
        # This is under 30M.
        
        # Replace backbone_eff with EfficientNet-B3
        self.backbone_eff = TorchVisionBackbone("efficientnet_b3", weights="DEFAULT").to(device)
        # EfficientNet-B3 features output 1536 channels
        
        # Add ResNet-18
        self.backbone_res = TorchVisionBackbone("resnet18", weights="DEFAULT").to(device)
        # ResNet-18 features output 512 channels
        
        # Fusion: Concatenate features (1536 + 512 = 2048)
        # Add a small MLP head with dropout
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2048, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, out_shape[0])
        )
        
        # Initialize weights for the new head
        for m in self.fusion_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        # Freeze backbones? No, fine-tune all.
        # But we need to be careful with learning rates.
        
        # Set up scaler
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        # Ensure float
        x = x.float()
        
        # Process through both backbones
        feat_eff = self.backbone_eff(x)  # [B, 1536]
        feat_res = self.backbone_res(x)  # [B, 512]
        
        # Fuse
        fused = torch.cat([feat_eff, feat_res], dim=1)  # [B, 2048]
        
        # Classify
        out = self.fusion_mlp(fused)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Different learning rates for backbones and head
        # Backbones: lower lr
        # Head: higher lr
        
        backbone_params = list(self.backbone_eff.parameters()) + list(self.backbone_res.parameters())
        head_params = list(self.fusion_mlp.parameters())
        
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