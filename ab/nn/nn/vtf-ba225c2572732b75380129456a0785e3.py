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
# ResNet-Style Bottleneck Block
# -------------------------------------------------
class ResNetBottleneck(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, dropout_prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.act(out)
        out = self.dropout(out)
        return out

class ResNetStream(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks, dropout_prob):
        super().__init__()
        # Projection layer to handle dynamic input channels
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False) if in_channels != out_channels else nn.Identity()
        self.bn_proj = nn.BatchNorm2d(out_channels) if in_channels != out_channels else nn.Identity()
        
        layers = []
        for i in range(num_blocks):
            stride = 2 if i == 0 else 1
            layers.append(ResNetBottleneck(out_channels, out_channels, stride=stride, dropout_prob=dropout_prob))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        x = self.bn_proj(self.proj(x))
        x = self.blocks(x)
        return x

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_ResNet_B"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbone A: EfficientNet-B3 (Strong pretrained, ~12M params)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # Backbone B: RegNet-Y-400MF (Different family, ~2.5M params)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Refinement Stream:
        # We initialize with a placeholder channel count (1280) and will re-initialize
        # the projection layer after probing the actual output channels of Backbone B.
        # This ensures the subsequent blocks (which operate on the fixed `out_channels`)
        # remain valid and efficient.
        self.refinement_stream = ResNetStream(1280, 128, num_blocks=2, dropout_prob=dropout_prob).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe Backbone B to determine its output channel dimension
            x_bf_probe = self.backbone_b(dummy)
            
            # Get the actual channel count from the probe
            if x_bf_probe.dim() == 4:
                actual_channels = x_bf_probe.shape[1]
            else:
                actual_channels = x_bf_probe.shape[1]

            # Re-initialize the projection layer of the refinement stream
            # to match the actual input channels of Backbone B.
            if self.refinement_stream.proj is not nn.Identity:
                # Replace the projection conv with one that takes actual_channels -> 128
                new_proj = nn.Conv2d(actual_channels, 128, kernel_size=1, bias=False).to(self.device)
                # Initialize weights
                nn.init.kaiming_uniform_(new_proj.weight, a=np.sqrt(5))
                self.refinement_stream.proj = new_proj
                # Ensure BN is on the correct device
                self.refinement_stream.bn_proj = nn.BatchNorm2d(128).to(self.device)
            
            # Now probe the full forward pass to get the fused dimension
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes).to(self.device)
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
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
        
        # Stream 1: EfficientNet-B3 Global Features
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # Stream 2: RegNet-Y-400MF Features -> ResNet Refinement
        x_bf = self.backbone_b(x)
        
        # Ensure x_bf is 4D for the refinement stream
        if x_bf.dim() == 2:
            # If flattened, we need to reshape. 
            x_bf = x_bf.view(x_bf.size(0), -1, 14, 14)
        elif x_bf.dim() != 4:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)

        # Ensure spatial dimensions are sufficient for the stream (which downsamples)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
        
        # Apply refinement
        f_bf = self.refinement_stream(x_bf)
        f_bf = adaptive_pool_flatten(f_bf)
        
        # Fusion
        fused = torch.cat([f_a, f_bf], dim=1)
        if is_probing: return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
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