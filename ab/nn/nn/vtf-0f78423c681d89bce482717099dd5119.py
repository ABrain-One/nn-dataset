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
# Net (Tri-Bone Fusion with Cross-Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Tri_Bone_Cross_Attn"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone Selection ---
        # 1. EfficientNet-B3: Strong, deep, SE blocks (from Model 1 & 2).
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # 2. RegNet-Y-400MF: Different bottleneck structure (from Model 1).
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # 3. MNASNet-0.5: Lightweight, different efficiency (from Model 2 & 3).
        self.backbone_c = TorchVision("mnasnet0_5", in_channels=3).to(device)

        # --- Fusion Head ---
        # We fuse the features from the three backbones.
        # To make the fusion more powerful than simple concatenation, we use a Cross-Attention mechanism.
        # The features are projected to a common dimension (e.g., 512) and then attention is applied.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe dimensions
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]
            
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            dim_c = f_c.shape[1]

            # Project all to a common dimension (512)
            proj_dim = 512
            self.proj_a = nn.Linear(dim_a, proj_dim).to(self.device)
            self.proj_b = nn.Linear(dim_b, proj_dim).to(self.device)
            self.proj_c = nn.Linear(dim_c, proj_dim).to(self.device)
            
            # Cross-Attention
            # We treat the three projected features as a sequence of length 3.
            # Q, K, V projections.
            self.q_proj = nn.Linear(proj_dim, proj_dim).to(self.device)
            self.k_proj = nn.Linear(proj_dim, proj_dim).to(self.device)
            self.v_proj = nn.Linear(proj_dim, proj_dim).to(self.device)
            
            # Output projection
            self.out_proj = nn.Linear(proj_dim, proj_dim).to(self.device)
            
            # Final Classifier
            # We concatenate the original features and the attention output?
            # Or just use the attention output?
            # Let's use the attention output + a direct path from the mean of the projections.
            # Actually, let's just use the attention output (which is a weighted sum of the V vectors).
            # The V vectors are the projected features.
            # So the output of attention is a vector of size proj_dim.
            # We add a direct path from the average of the projected features to preserve information.
            
            self.classifier = nn.Linear(proj_dim * 2, num_classes).to(self.device)

        self.train()

    def _init_params(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Process backbones
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        # Project
        p_a = self.proj_a(f_a)
        p_b = self.proj_b(f_b)
        p_c = self.proj_c(f_c)
        
        # Stack for Attention: (B, 3, D)
        seq = torch.stack([p_a, p_b, p_c], dim=1)
        
        # Cross-Attention
        q = self.q_proj(seq)
        k = self.k_proj(seq)
        v = self.v_proj(seq)
        
        # Attention scores: (B, 3, 3)
        scores = torch.bmm(q, k.transpose(1, 2)) / (seq.shape[-1] ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Weighted sum: (B, 3, D)
        attn_out = torch.bmm(attn_weights, v)
        
        # Mean pool to get a single vector: (B, D)
        attn_mean = attn_out.mean(dim=1)
        
        # Direct path: Mean of projections
        direct_mean = seq.mean(dim=1)
        
        # Concatenate
        fused = torch.cat([attn_mean, direct_mean], dim=1)
        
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