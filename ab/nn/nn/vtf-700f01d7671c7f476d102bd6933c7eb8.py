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
    return x.flatten(1) if x.ndim > 4 else x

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
# Net (Dual-Branch Fusion with ResNet50 and ResNet18)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_Branch_Res50_Res18"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Branch A: ResNet50 (Strong, deeper features)
        # ~23.5M params
        self.backbone_a = TorchVision("resnet50", in_channels=3).to(device)

        # Branch B: ResNet18 (Lighter, different scale/receptive field)
        # ~11.7M params
        # Total ~35M params. This is slightly over 30M.
        # Let's use ResNet18 + MobileNetV2 to be safe?
        # MobileNetV2 is ~2.2M. ResNet50 is 23.5M. Total 25.7M. Safe.
        # Let's swap Branch B to MobileNetV2 for safety and diversity.
        
        # Re-initializing to ensure correct architecture
        self.backbone_b = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        # Note: TorchVision wrapper for MobileNetV2 needs care.
        # torchvision.models.mobilenet_v2 returns a model with .features and .classifier.
        # If we truncate 1 layer, we remove .classifier.
        # The output of .features is a 4D tensor (B, 1280, H, W).
        # adaptive_pool_flatten will handle it.

        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        # Add a small MLP head for better fusion
        self.classifier = nn.Sequential(
            nn.Linear(dim_fused, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, num_classes)
        )
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Branch A: ResNet50
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Branch B: MobileNetV2
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        fused = torch.cat([f_a, f_b], dim=1)
        if is_probing: return fused
        return self.classifier(fused)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential Learning Rates
        # Backbone A (ResNet50): Lower LR to preserve strong features
        # Backbone B (MobileNetV2): Medium LR
        # Head: Higher LR
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters())
        params_head = list(self.classifier.parameters())

        param_groups = [
            {"params": params_a, "lr": lr * 0.1},
            {"params": params_b, "lr": lr * 0.5},
            {"params": params_head, "lr": lr * 10}
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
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