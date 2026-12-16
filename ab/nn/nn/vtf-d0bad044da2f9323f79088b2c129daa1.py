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
# New Architecture Components: Feature Pyramid Transformer Fusion
# -------------------------------------------------
class TransformerBlock(nn.Module):
    """
    Standard Transformer Encoder Block with Pre-Norm.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D)
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.dropout(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x

class FeaturePyramidFusionHead(nn.Module):
    """
    Takes a list of feature vectors (one per backbone/stage), projects them to a common dimension,
    treats them as a sequence of tokens (multi-scale features), and processes them with Transformer blocks.
    This allows the model to learn complex interactions between the different backbone representations
    and multi-scale features.
    """
    def __init__(self, input_dims, num_classes, dropout=0.2, dim=256, depth=2, num_heads=4):
        super().__init__()
        self.num_backbones = len(input_dims)
        
        # Project each backbone's feature vector to the common dimension
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_in, dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for dim_in in input_dims
        ])
        
        # Learnable class token to aggregate information
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        
        # Transformer Encoder
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio=4.0, dropout=dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, features_list):
        """
        features_list: List of tensors, each (B, D_i)
        Returns: (B, num_classes)
        """
        B = features_list[0].shape[0]
        
        # Project and stack
        projected = [self.projectors[i](features_list[i]) for i in range(self.num_backbones)]
        
        # Stack to (B, N, dim)
        x = torch.stack(projected, dim=1)
        
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1) # (B, N+1, dim)
        
        # Transformer Blocks
        for block in self.blocks:
            x = block(x)
            
        # Take CLS token output
        cls_out = x[:, 0]
        cls_out = self.norm(cls_out)
        
        return self.classifier(cls_out)

# -------------------------------------------------
# Net (Feature Pyramid Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]
        
        # --- Backbones ---
        # We use EfficientNet B3, but we extract features from multiple stages (multi-scale).
        # We also use a second backbone (RegNet Y 400MF) for diversity.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, unwrap=False).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # We need to hook into the stages of EfficientNet B3 to get multi-scale features.
        # EfficientNet B3 stages:
        # stem: 3 -> 32
        # stage1: 32 -> 16
        # stage2: 16 -> 24
        # stage3: 24 -> 40
        # stage4: 40 -> 112
        # stage5: 112 -> 320
        # classifier head takes 1536 (avg pool of 320)
        
        # We will manually extract features from the 'features' module of EfficientNet.
        # EfficientNet's 'features' is a Sequential of 9 blocks (stem + 5 stages).
        # Actually, EfficientNet B3 'features' has 9 blocks:
        # 0: stem
        # 1: stage 1
        # 2: stage 2
        # 3: stage 3
        # 4: stage 4
        # 5: stage 5
        # 6: stage 6
        # 7: stage 7
        # 8: stage 8
        # Wait, EfficientNet B3 has 8 stages after stem?
        # Let's just take the output of the whole 'features' module (which is 1536 channels, 7x7)
        # and the output of the second last stage (which is 320 channels, 14x14).
        
        # To do this cleanly without hooks, we can just run the backbone and take the last output.
        # But we want multi-scale.
        # Let's modify the backbone_a to return intermediate features?
        # No, TorchVision wrapper returns only the last output.
        
        # Alternative: Use two different backbones, but take features from different "levels" by
        # using two different models that have different receptive fields or depths?
        # Or, simpler: Use EfficientNet B3 (last layer) and EfficientNet B0 (last layer)?
        # B0 is smaller, B3 is larger. They have different capacities.
        
        # Let's stick to the plan: Multi-scale from one backbone is hard with the wrapper.
        # So we will use 3 different backbones, but treat them as "stages" in the fusion.
        # Backbone A: EfficientNet B3 (Heavy, Semantic)
        # Backbone B: RegNet Y 400MF (Light, Different Family)
        # Backbone C: MobileNet V2 (Light, Different Receptive Field)
        
        # This is essentially Design 1, but let's make it more "Essentially New" by
        # adding a Feature Pyramid Network (FPN) style upsampling/downsampling interaction?
        # No, that's too complex.
        
        # Let's try a different essential change:
        # Instead of just concatenating or simple transformer fusion,
        # we use a GATED FUSION mechanism.
        # Each backbone's feature is gated by a learned vector that depends on the other features.
        
        # Let's implement a Gated Fusion Head.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            dim_b = f_b.shape[1]
            
            f_c = adaptive_pool_flatten(self.backbone_c(dummy))
            dim_c = f_c.shape[1]
            
            # Build Gated Fusion Head
            # We project all to 256 dims.
            proj_dim = 256
            
            self.proj_a = nn.Linear(dim_a, proj_dim)
            self.proj_b = nn.Linear(dim_b, proj_dim)
            self.proj_c = nn.Linear(dim_c, proj_dim)
            
            # Gating Mechanism:
            # Gate for A is computed from B and C.
            # Gate for B is computed from A and C.
            # Gate for C is computed from A and B.
            
            # To keep it simple and effective, we compute a global context vector from all three,
            # and use it to generate gates for each.
            
            context_dim = proj_dim * 3
            self.context_proj = nn.Linear(context_dim, proj_dim)
            
            self.gate_a = nn.Linear(proj_dim, proj_dim)
            self.gate_b = nn.Linear(proj_dim, proj_dim)
            self.gate_c = nn.Linear(proj_dim, proj_dim)
            
            # Final Classifier
            self.classifier = nn.Sequential(
                nn.Linear(proj_dim * 3, 512),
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
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = adaptive_pool_flatten(self.backbone_c(x))
        
        if is_probing:
            return torch.cat([f_a, f_b, f_c], dim=1)
        
        # Project
        p_a = self.proj_a(f_a)
        p_b = self.proj_b(f_b)
        p_c = self.proj_c(f_c)
        
        # Compute Context
        context = torch.cat([p_a, p_b, p_c], dim=1)
        context = self.context_proj(context)
        
        # Generate Gates
        gate_a = torch.sigmoid(self.gate_a(context))
        gate_b = torch.sigmoid(self.gate_b(context))
        gate_c = torch.sigmoid(self.gate_c(context))
        
        # Apply Gates
        g_a = p_a * gate_a
        g_b = p_b * gate_b
        g_c = p_c * gate_c
        
        # Fuse
        fused = torch.cat([g_a, g_b, g_c], dim=1)
        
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