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
    return x.flatten(1) if x.ndim > 2 else x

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
# Custom CNN Block (Distinct from Fractal)
# -------------------------------------------------
class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout_prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        
        # Shortcut
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.drop(out)
        out += identity
        return self.act(out)

class CustomCNN(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_prob):
        super().__init__()
        # Simple deep CNN to process features from backbone B
        # Input: 1280 channels (from EfficientNet B1 features), Output: 128 channels
        # We use stride 2 to reduce spatial dimensions significantly
        self.block1 = ResidualConvBlock(in_channels, 256, stride=2, dropout_prob=dropout_prob)
        self.block2 = ResidualConvBlock(256, 256, stride=1, dropout_prob=dropout_prob)
        self.block3 = ResidualConvBlock(256, out_channels, stride=2, dropout_prob=dropout_prob)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x

# -------------------------------------------------
# Net (Tri-Branch Fusion with Custom CNN)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Tri_Branch_CustomCNN"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Branch A: EfficientNet B3 (Strong global features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Branch B: EfficientNet B1 (Processed by Custom CNN)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        # EfficientNet B1 features have 1280 channels
        self.custom_cnn = CustomCNN(1280, 128, dropout_prob).to(device)

        # Branch C: MobileNetV2 (Lightweight, different inductive bias)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        for m in self.custom_cnn.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Branch A: EfficientNet B3
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Branch B: EfficientNet B1 -> Custom CNN
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        # Ensure spatial size is sufficient for the CNN (input 224 -> B1 features ~28x28)
        # Custom CNN reduces spatial size by factor of 4 (stride 2 twice)
        f_b = adaptive_pool_flatten(self.custom_cnn(x_b))
        
        # 3. Branch C: MobileNetV2
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        if is_probing: return fused
        return self.classifier(fused)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential Learning Rates
        # Backbone A (B3): Lower LR to preserve strong features
        # Backbone B (B1) + Custom CNN: Higher LR to adapt and learn new features
        # Backbone C (MobileNet): Medium LR
        # Classifier: Highest LR
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters()) + list(self.custom_cnn.parameters())
        params_c = list(self.backbone_c.parameters())
        params_head = list(self.classifier.parameters())

        param_groups = [
            {"params": params_a, "lr": lr * 0.1},
            {"params": params_b, "lr": lr},
            {"params": params_c, "lr": lr * 0.5},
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