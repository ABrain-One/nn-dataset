import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

class BackboneWrapper(nn.Module):
    def __init__(self, model_name, weights="DEFAULT", in_channels=3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.model = getattr(torchvision.models, model_name)(pretrained=True)
        
        # Extract features
        if model_name.startswith("convnext"):
            self.features = nn.Sequential(
                self.model.stem,
                self.model.stages,
                self.model.norm
            )
            self.out_dim = self.model.features_dim
        elif model_name.startswith("efficientnet"):
            self.features = self.model.features
            # Find the output dim of features
            # EfficientNet features output channels depend on the model
            # For B0: 1280, B1: 1280, B2: 1408, B3: 1536
            if "b0" in model_name:
                self.out_dim = 1280
            elif "b1" in model_name:
                self.out_dim = 1280
            elif "b2" in model_name:
                self.out_dim = 1408
            elif "b3" in model_name:
                self.out_dim = 1536
            else:
                self.out_dim = 1280
        elif model_name.startswith("regnet"):
            self.features = nn.Sequential(
                self.model.stem,
                self.model.blocks
            )
            self.out_dim = self.model.head.fc.in_features
        elif model_name.startswith("resnet"):
            self.features = nn.Sequential(
                self.model.conv1, self.model.bn1, self.model.relu,
                self.model.maxpool, self.model.layer1, self.model.layer2,
                self.model.layer3, self.model.layer4
            )
            self.out_dim = self.model.fc.in_features
        elif model_name.startswith("mobilenet"):
            self.features = self.model.features
            self.out_dim = 1280
        else:
            # Generic: remove last module
            layers = list(self.model.children())
            self.features = nn.Sequential(*layers[:-1])
            self.out_dim = None

    def forward(self, x):
        x = self.adapter(x)
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_p = float(prm.get('dropout', 0.2))
        self.num_classes = out_shape[0]
        
        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Backbone A: ConvNeXt-Tiny (~28M params) - too big with another backbone
        # Let's use ConvNeXt-Tiny alone? No, let's use a combo that fits.
        # ConvNeXt-Tiny: ~28M. Too big to combine.
        # Let's use EfficientNet-B3 (12M) + RegNetY-400MF (4M) = 16M. Similar to Model 1.
        # But I want something different. Let me use:
        # EfficientNet-B2 (9M) + RegNetY-400MF (4M) + small MLP = ~14M
        # Or: ConvNeXv2? Not available.
        # Let me try: EfficientNet-B3 (12M) + MobileNetV2 (3.4M) = 15.4M + head
        # That's distinct from the model to improve (which uses B3 + B1).
        
        self.backbone_a = BackboneWrapper("efficientnet_b3", weights="DEFAULT", in_channels=in_ch).to(device)
        self.backbone_b = BackboneWrapper("mobilenet_v2", weights="DEFAULT", in_channels=in_ch).to(device)
        
        dim_a = self.backbone_a.out_dim
        dim_b = self.backbone_b.out_dim
        total_dim = dim_a + dim_b
        
        # Two-layer MLP head with dropout
        self.head = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(256, self.num_classes)
        ).to(device)
        
        # Initialize head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)
        self._total_steps = 0
        self._current_step = 0
        self._base_lr = 0.01

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float()
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
        
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)
        
        fused = torch.cat([f_a, f_b], dim=1)
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self._base_lr = float(prm['lr'])
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        # Differential learning rates: backbones get 0.1x, head gets full lr
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.head.parameters())
        
        backbone_ids = {id(p) for p in backbone_params}
        head_params_filtered = [p for p in head_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': self._base_lr * 0.1},
            {'params': head_params_filtered, 'lr': self._base_lr}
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
        
        # Estimate total steps
        total_steps = len(train_data)
        self._total_steps = total_steps
        self._current_step = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_iter):
            inputs = inputs.to(self.device).float()
            labels = labels.to(self.device)
            
            # Cosine LR decay within the single epoch
            progress = self._current_step / max(total_steps - 1, 1)
            lr_scale = 0.5 * (1 + np.cos(np.pi * progress))
            
            # Update LR for each param group
            for i, group in enumerate(self.optimizer.param_groups):
                base = self._base_lr * 0.1 if i == 0 else self._base_lr
                group['lr'] = base * lr_scale
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast("cuda", enabled=self.use_amp):
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
            
            if not torch.isfinite(loss):
                self._current_step += 1
                continue
            
            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            scaler.step(self.optimizer)
            scaler.update()
            
            self._current_step += 1
        
        del train_iter
        gc.collect()