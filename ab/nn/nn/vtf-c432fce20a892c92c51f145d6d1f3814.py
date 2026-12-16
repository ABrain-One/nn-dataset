import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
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
# New Architectural Components
# -------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Fuses features from multiple sources using Cross-Attention.
    Input: List of feature vectors (B, D_i) or feature maps.
    We will use feature vectors (flattened) for simplicity in the head, 
    or keep spatial if possible. 
    Given the training setup flattens to vector, we operate on vectors.
    
    Query: From Source A
    Key/Value: From Source B
    """
    def __init__(self, dim_a, dim_b, num_heads=8, dropout=0.1):
        super().__init__()
        self.dim_a = dim_a
        self.dim_b = dim_b
        self.num_heads = num_heads
        head_dim = dim_a // num_heads
        if head_dim <= 0:
            self.num_heads = 1
            head_dim = dim_a
            
        self.q_proj = nn.Linear(dim_a, dim_a)
        self.k_proj = nn.Linear(dim_b, dim_a)
        self.v_proj = nn.Linear(dim_b, dim_a)
        self.out_proj = nn.Linear(dim_a, dim_a)
        
        self.norm1 = nn.LayerNorm(dim_a)
        self.norm2 = nn.LayerNorm(dim_a)
        self.dropout = nn.Dropout(dropout)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_a, dim_a * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_a * 2, dim_a),
            nn.Dropout(dropout)
        )

    def forward(self, x_a, x_b):
        # x_a: (B, D_a)
        # x_b: (B, D_b)
        
        # Project to common dimension
        q = self.q_proj(x_a) # (B, D_a)
        k = self.k_proj(x_b) # (B, D_a)
        v = self.v_proj(x_b) # (B, D_a)
        
        # Multi-head attention
        B, D = q.shape
        H = self.num_heads
        head_dim = D // H
        
        q = q.view(B, H, head_dim).transpose(1, 2) # (B, H, head_dim)
        k = k.view(B, H, head_dim).transpose(1, 2)
        v = v.view(B, H, head_dim).transpose(1, 2)
        
        # Attention scores
        scale = torch.sqrt(torch.tensor(head_dim, dtype=q.dtype, device=q.device))
        attn = torch.bmm(q, k.transpose(1, 2)) / scale # (B, H, head_dim)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.bmm(attn, v) # (B, H, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, D)
        
        out = self.out_proj(out)
        out = self.norm1(x_a + out)
        
        # FFN
        ffn_out = self.ffn(out)
        out = self.norm2(out + ffn_out)
        
        return out


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # 1. Backbone A: EfficientNet B0 (Lightweight, strong)
        self.backbone_a = TorchVision("efficientnet_b0", in_channels=3).to(device)
        
        # 2. Backbone B: RegNet Y 800MF (Different family, efficient)
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=3).to(device)
        
        # 3. Backbone C: ResNet 18 (Classic, lightweight)
        self.backbone_c = TorchVision("resnet18", in_channels=3).to(device)
        
        # 4. Feature Projection Heads to align dimensions for Cross-Attention
        # We will probe dimensions first, then build the fusion module.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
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
            
            # Target dimension for attention. Let's use the max dimension or a fixed one.
            # EfficientNet B0 features are 1280. RegNet 800MF is 1280? ResNet18 is 512.
            # Let's project all to a common dimension, e.g., 512 or 768.
            # To save parameters, we use a smaller common_dim.
            common_dim = 512
            
            self.proj_a = nn.Linear(dim_a, common_dim)
            self.proj_b = nn.Linear(dim_b, common_dim)
            self.proj_c = nn.Linear(dim_c, common_dim)
            
            # Cross Attention: A attends to B, and C attends to the result?
            # Or a simple fusion: 
            # 1. Project all to common_dim
            # 2. Cross Attention between A and B
            # 3. Concatenate with C (or cross attention C with AB)
            
            # Let's do:
            # AB = CrossAttention(A, B)
            # Final = Concat(AB, C)
            
            self.cross_attn_ab = CrossAttentionFusion(common_dim, common_dim, num_heads=8, dropout=dropout_prob)
            
            # Final Classifier Input Dim: common_dim (from AB) + dim_c (from C)
            # Or project C to common_dim too and concat?
            # Let's project C to common_dim as well for symmetry in the head.
            # Final Input: 2 * common_dim
            
            self.classifier = nn.Sequential(
                nn.Linear(common_dim * 2, common_dim),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(common_dim, num_classes)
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
        
        # Extract features
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        if is_probing:
            # Return a dummy vector of the correct size for probing if needed, 
            # but since we build classifier in init, we just return the fused vector.
            pass
            
        # Project to common dimension
        p_a = self.proj_a(f_a)
        p_b = self.proj_b(f_b)
        p_c = self.proj_c(f_c)
        
        # Cross Attention between A and B
        fused_ab = self.cross_attn_ab(p_a, p_b)
        
        # Concatenate with C
        final_feat = torch.cat([fused_ab, p_c], dim=1)
        
        if is_probing:
            return final_feat
            
        return self.classifier(final_feat)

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