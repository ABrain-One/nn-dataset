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
# Gated Fusion Module
# -------------------------------------------------
class GatedFusion(nn.Module):
    """
    Sample-dependent gated fusion between two backbone features.
    gate = sigmoid(fc(cat[f_a, f_b]))
    out = gate * f_a + (1 - gate) * f_b
    with LayerNorm and a small FFN.
    """
    def __init__(self, dim_a, dim_b, hidden_dim=None, dropout=0.1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = (dim_a + dim_b) // 4
        
        # Project B to A's dimension
        self.proj_b = nn.Sequential(
            nn.Linear(dim_b, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim_a),
        )
        
        # Gate: from concatenated [f_a, f_b_proj] -> dim_a
        self.gate_fc = nn.Linear(dim_a * 2, dim_a)
        
        # Post-fusion FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_a, dim_a),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_a, dim_a),
        )
        
        self.norm1 = nn.LayerNorm(dim_a)
        self.norm2 = nn.LayerNorm(dim_a)
        
    def forward(self, f_a, f_b):
        # f_a: (B, dim_a), f_b: (B, dim_b)
        f_b_proj = self.proj_b(f_b)  # (B, dim_a)
        
        # Compute gate
        cat = torch.cat([f_a, f_b_proj], dim=1)  # (B, 2*dim_a)
        gate = torch.sigmoid(self.gate_fc(cat))  # (B, dim_a)
        
        # Gated combination
        fused = gate * f_a + (1.0 - gate) * f_b_proj
        
        # Residual + FFN
        x = self.norm1(fused)
        x = self.norm2(x + self.ffn(x))
        
        return x

# -------------------------------------------------
# Net (Gated Cross-Backbone Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Gated_Cross_Backbone_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=1 keeps spatial feature map
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # B3 final spatial: 1536 channels
        # B1 final spatial: 1280 channels
        dim_a = 1536
        dim_b = 1280
        
        # 1x1 conv to reduce B1 spatial channels before pooling (saves params, adds spatial info)
        self.b1_reduce = nn.Sequential(
            nn.Conv2d(dim_b, 256, kernel_size=1, bias=False),
            nn.GELU(),
        )
        
        # Gated fusion: operates on pooled vectors
        self.fusion = GatedFusion(dim_a, 256, hidden_dim=384, dropout=dropout_prob)
        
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
        # Initialize gate FC to output ~0.5 (sigmoid(0)=0.5) for balanced start
        nn.init.zeros_(self.fusion.gate_fc.weight)
        nn.init.zeros_(self.fusion.gate_fc.bias)
        # Init proj_b
        for m in self.fusion.proj_b.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Init FFN
        for m in self.fusion.ffn.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Init 1x1 conv
        nn.init.kaiming_uniform_(self.b1_reduce[0].weight, a=np.sqrt(5))

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # B3: spatial feature map -> GAP
        feat_a = self.backbone_a(x)
        f_a = adaptive_pool_flatten(feat_a)  # (B, 1536)
        
        # B1: spatial feature map -> 1x1 reduce -> GAP
        feat_b = self.backbone_b(x)
        if feat_b.dim() == 2:
            feat_b = feat_b.unsqueeze(-1).unsqueeze(-1)
        feat_b = self.b1_reduce(feat_b)  # (B, 256, H, W)
        f_b = adaptive_pool_flatten(feat_b)  # (B, 256)
        
        # Gated fusion
        fused = self.fusion(f_a, f_b)  # (B, 1536)
        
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