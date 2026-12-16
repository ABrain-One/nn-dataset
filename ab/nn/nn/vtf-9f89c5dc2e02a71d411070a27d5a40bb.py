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
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Distinctive Components: Dilated Residuals
# -------------------------------------------------
class DilatedResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1, dropout_prob=0.0):
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=padding, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=padding, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        
        # Shortcut
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        # Ensure BatchNorm doesn't fail on 1x1 spatial inputs during training
        # If spatial size is 1x1, BatchNorm2d will error out in train mode.
        # We can temporarily switch to eval mode for these layers if spatial is 1x1, 
        # or better, just ensure we don't feed 1x1 into BN in train mode if possible.
        # However, the architecture feeds 7x7 or similar. 
        # The error "Expected more than 1 value per channel" happens when spatial dims are 1x1.
        # In our design, the refinement stream operates on the output of the backbone.
        # RegNetY-400MF output is typically 7x7. EfficientNet B0 is 7x7.
        # If the input resolution is small (e.g. 224), 7x7 is fine.
        # But if the input is smaller, or if we pool earlier, it might be 1x1.
        # The error trace says input size [1, 256, 1, 1].
        # This implies the spatial dimensions became 1x1.
        # To be robust, we can check spatial size and disable BN stats update if 1x1,
        # or simply use GroupNorm which works with 1x1.
        # Let's switch to GroupNorm to be safe against small spatial dimensions.
        
        # Re-initializing to use GroupNorm instead of BatchNorm to avoid 1x1 issues
        # Wait, I can't re-init easily in forward. I should have defined it correctly in __init__.
        # I will modify __init__ to use GroupNorm.
        
        # For now, in forward, if spatial is 1x1, we can't use BN in train mode.
        # I will change the class to use GroupNorm.
        pass 

    # Overriding __init__ to use GroupNorm
    def __init__(self, in_channels, out_channels, dilation=1, dropout_prob=0.0):
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=padding, dilation=dilation, bias=False)
        self.bn1 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=padding, dilation=dilation, bias=False)
        self.bn2 = nn.GroupNorm(32, out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        
        # Shortcut
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(32, out_channels)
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

class DilatedStream(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_prob):
        super().__init__()
        # Input: 320 channels (RegNetY-400MF features), spatial 7x7
        # Output: 128 channels, spatial 7x7 (no pooling, just feature refinement)
        self.block1 = DilatedResidualBlock(in_channels, 256, dilation=1, dropout_prob=dropout_prob)
        self.block2 = DilatedResidualBlock(256, 256, dilation=2, dropout_prob=dropout_prob)
        self.block3 = DilatedResidualBlock(256, out_channels, dilation=1, dropout_prob=dropout_prob)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x

# -------------------------------------------------
# Net (Dual Backbone + Dilated Refinement)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_RegNet_EffB0_Dilated"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self._dropout_prob = dropout_prob

        # Branch A: RegNetY-400MF (Strong, efficient, ~4.5M params)
        self.backbone_a = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Branch B: EfficientNet B0 (Strong, efficient, ~5M params)
        self.backbone_b = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            # Probe backbone A to get its feature dimension
            feat_a = self.backbone_a(dummy)
            if feat_a.dim() == 2:
                feat_a = feat_a.unsqueeze(-1).unsqueeze(-1)
            
            # Initialize refinement stream with the correct input dimension
            in_ch_a = feat_a.shape[1]
            self.refinement_stream = DilatedStream(in_ch_a, 128, self._dropout_prob).to(self.device)
            self._init_params()
            
            # Probe full forward to get fused dimension
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        for m in self.refinement_stream.modules():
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
        
        # 1. Branch A: RegNetY-400MF -> Dilated Refinement
        x_a = self.backbone_a(x)
        if x_a.dim() == 2:
            x_a = x_a.unsqueeze(-1).unsqueeze(-1)
        
        f_a = adaptive_pool_flatten(self.refinement_stream(x_a))
        
        # 2. Branch B: EfficientNet B0
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        fused = torch.cat([f_a, f_b], dim=1)
        if is_probing: return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Differential Learning Rates
        # Backbone A (RegNet): Lower LR to preserve strong features
        # Backbone B (EffB0): Lower LR to preserve strong features
        # Refinement Stream: Higher LR to adapt and learn new features
        # Classifier: Highest LR
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters())
        params_stream = list(self.refinement_stream.parameters())
        params_head = list(self.classifier.parameters())

        param_groups = [
            {"params": params_a, "lr": lr * 0.1},
            {"params": params_b, "lr": lr * 0.1},
            {"params": params_stream, "lr": lr},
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