import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

# -------------------------------------------------
# Wrapper & Helpers (FIXED)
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
# AMP / Hyperparams (FIXED)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Lightweight Bilinear Fusion with Gated Combination
# -------------------------------------------------
class BilinearGatedFusion(nn.Module):
    """
    Lightweight fusion that captures cross-modal interactions via:
    1. 1x1 projections to common dimension
    2. Bilinear interaction (element-wise product + sum)
    3. Gated combination with learned soft weights
    4. Small 3x3 conv for local spatial context
    5. Global average pooling
    """
    def __init__(self, dim_a, dim_b, dim_out=128):
        super().__init__()
        self.dim_out = dim_out
        
        # Project each backbone's features to common dimension
        self.proj_a = nn.Conv2d(dim_a, dim_out, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(dim_b, dim_out, kernel_size=1, bias=False)
        
        # Bilinear interaction: compute a*b, a+b, and individual features
        # This gives 4*dim_out channels capturing multiplicative and additive interactions
        self.bilinear_proj = nn.Conv2d(dim_out * 4, dim_out, kernel_size=1, bias=False)
        
        # Gated combination: learn per-channel, per-location weights
        self.gate_proj = nn.Conv2d(dim_out * 2, dim_out, kernel_size=1, bias=False)
        
        # Small 3x3 conv for local spatial context refinement
        self.local_conv = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim_out, dim_out, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )
        
        # LayerNorm for stability (applied per-channel on spatial dims)
        self.ln = nn.LayerNorm(dim_out)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Initialize gate bias to 0 so sigmoid starts at 0.5 (balanced)
        if self.gate_proj.bias is not None:
            nn.init.zeros_(self.gate_proj.bias)
    
    def forward(self, feat_a, feat_b):
        # feat_a: (B, C_a, H, W), feat_b: (B, C_b, H, W)
        
        # 1. Project to common dimension
        a = self.proj_a(feat_a)  # (B, D, H, W)
        b = self.proj_b(feat_b)  # (B, D, H, W)
        
        # 2. Bilinear interactions
        a_b = a * b          # element-wise product
        a_p_b = a + b        # element-wise sum
        # Stack: [a, b, a*b, a+b] -> (B, 4*D, H, W)
        interactions = torch.cat([a, b, a_b, a_p_b], dim=1)
        
        # Project interactions back to D
        fused = self.bilinear_proj(interactions)  # (B, D, H, W)
        
        # 3. Gated combination: learn per-location, per-channel weights
        gate_input = torch.cat([a, b], dim=1)  # (B, 2*D, H, W)
        gate = torch.sigmoid(self.gate_proj(gate_input))  # (B, D, H, W)
        
        # Combine: gate selects between the bilinear-fused features and the individual features
        # This allows the model to learn how much to trust each backbone locally
        a_gate = gate * a + (1 - gate) * b  # (B, D, H, W)
        
        # Blend bilinear and gated
        fused = 0.5 * fused + 0.5 * a_gate
        
        # 4. Local spatial context refinement
        fused = self.local_conv(fused)
        
        # 5. LayerNorm (per-channel)
        fused_ln = self.ln(fused.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        # 6. Global average pooling
        fused_vec = fused_ln.mean(dim=[2, 3])  # (B, D)
        
        return fused_vec

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "BilinearGatedFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial feature maps
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Align spatial dimensions
            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Use 128 as output dimension for lightweight fusion
            dim_out = 128
            
        self.fusion = BilinearGatedFusion(dim_a, dim_b, dim_out).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
        # Initialize classifier
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)
        
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Align spatial dimensions
        if feat_a.shape[2:] != feat_b.shape[2:]:
            if feat_a.shape[2] < feat_b.shape[2]:
                feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
            else:
                feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
        
        fused = self.fusion(feat_a, feat_b)
        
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