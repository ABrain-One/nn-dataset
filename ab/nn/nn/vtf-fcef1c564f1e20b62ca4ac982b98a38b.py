import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
import torch.nn.functional as F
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
# Custom Modules
# -------------------------------------------------
class AttentionGate(nn.Module):
    """
    Lightweight attention gate to re-weight feature vectors.
    Input: (B, D)
    Output: (B, D)
    """
    def __init__(self, dim, dropout_prob=0.0):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, D)
        return x * self.fc(x)

# -------------------------------------------------
# Net (Tri-Stream Fusion: EfficientNetB3, RegNetY, RawCNN)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Tri_Stream_Eff_RegNet_Raw"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.dropout_prob = dropout_prob # Store for later use

        # --- Backbone A: EfficientNet B3 (Strong, dense features) ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        # --- Backbone B: RegNet Y 400MF (Different inductive bias, efficient) ---
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Stream C: Raw CNN (Extracts low-level features directly from input) ---
        # This stream is trained from scratch, providing complementary features
        # to the pretrained backbones which focus on high-level semantics.
        self.raw_stream = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Dropout2d(p=dropout_prob),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(dropout_prob)
        )
        
        # Initialize Raw Stream
        for m in self.raw_stream.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        dropout_prob = self.dropout_prob
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            # Use a dummy input size of 224x224 for probing, as backbones expect it
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        # Build Fusion Head
        # 1. Attention Gate on concatenated features
        self.attention_gate = AttentionGate(dim_fused, dropout_prob).to(self.device)
        
        # 2. MLP Classifier
        # fused_dim -> 1024 -> num_classes
        self.classifier = nn.Sequential(
            nn.Linear(dim_fused, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(1024, num_classes)
        ).to(self.device)
        
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)

        # Stream A: EfficientNet B3
        f_a = adaptive_pool_flatten(self.backbone_a(x))

        # Stream B: RegNet Y 400MF
        f_b = adaptive_pool_flatten(self.backbone_b(x))

        # Stream C: Raw CNN
        f_c = self.raw_stream(x)

        fused = torch.cat([f_a, f_b, f_c], dim=1)
        if is_probing:
            return fused
        
        # Apply Attention
        gated = self.attention_gate(fused)
        
        # Classify
        return self.classifier(gated)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        # Differentiated Learning Rates:
        # 1. Backbones (Pretrained): Low LR to preserve features, allow slight adaptation.
        # 2. Raw Stream & Classifier (Scratch): Higher LR to learn quickly.
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        backbone_ids = set(id(p) for p in backbone_params)
        
        new_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': lr * 0.1},
            {'params': new_params, 'lr': lr}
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