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
# Attention Fusion Module
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Cross-attention
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, x, y):
        # x: (B, L, D) - Query from backbone A
        # y: (B, L, D) - Key/Value from backbone B
        
        # Cross-attention: Query=x, Key=y, Value=y
        # Residual connection
        attn_out, _ = self.attn(self.norm1(x), self.norm1(y), self.norm1(y))
        x = x + attn_out
        
        # Feed-forward
        x = x + self.ffn(self.norm2(x))
        
        # Final normalization
        return self.norm3(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossAttentionFusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones
        # EfficientNet-B3: Output spatial 7x7, channels 1536
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        
        # EfficientNet-B1: Output spatial 7x7, channels 1280
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        # Project both to a common dimension D for attention
        # EfficientNet-B3 output: 1536
        # EfficientNet-B1 output: 1280
        # Let's project to 512 or 768 to keep parameter count reasonable and computation fast.
        # 7x7 = 49 tokens.
        # D = 512 seems good.
        self.proj_a = nn.Sequential(
            nn.Conv2d(1536, 512, kernel_size=1),
            nn.GELU()
        )
        self.proj_b = nn.Sequential(
            nn.Conv2d(1280, 512, kernel_size=1),
            nn.GELU()
        )
        
        # Cross-Attention Fusion
        # We treat the spatial features as sequences of tokens.
        # We will fuse A and B. 
        # Strategy: 
        # 1. Project A to 512 channels, flatten to (B, 49, 512)
        # 2. Project B to 512 channels, flatten to (B, 49, 512)
        # 3. Cross-attention where A queries B, and B queries A.
        # 4. Add them or concatenate? 
        # Let's do bidirectional cross-attention.
        # A' = A + CrossAttn(A, B)
        # B' = B + CrossAttn(B, A)
        # Then pool both and concatenate? Or just pool the fused representation?
        # Let's pool A' and B' and concatenate for the classifier.
        
        self.fuse_a_to_b = CrossAttentionFusion(512, num_heads=8, dropout=dropout_prob)
        self.fuse_b_to_a = CrossAttentionFusion(512, num_heads=8, dropout=dropout_prob)
        
        # We need to infer dimensions dynamically to build the classifier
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
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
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
        
        # Get spatial features from backbones
        # EfficientNet-B3 with truncate=2 removes the head (AdaptiveAvgPool + Flatten + Dropout + Linear)
        # So it outputs a 4D tensor (B, 1536, 7, 7)
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Project to common dimension 512
        feat_a = self.proj_a(feat_a) # (B, 512, 7, 7)
        feat_b = self.proj_b(feat_b) # (B, 512, 7, 7)
        
        # Flatten spatial dimensions to get sequence of tokens
        # (B, 512, 7, 7) -> (B, 49, 512)
        B, C, H, W = feat_a.shape
        feat_a_seq = feat_a.flatten(2).transpose(1, 2) # (B, H*W, C)
        feat_b_seq = feat_b.flatten(2).transpose(1, 2) # (B, H*W, C)
        
        # Cross-Attention Fusion
        # A attends to B
        fused_a = self.fuse_a_to_b(feat_a_seq, feat_b_seq)
        # B attends to A
        fused_b = self.fuse_b_to_a(feat_b_seq, feat_a_seq)
        
        # Pool the fused features
        # Global Average Pooling over the spatial tokens
        pooled_a = fused_a.mean(dim=1) # (B, 512)
        pooled_b = fused_b.mean(dim=1) # (B, 512)
        
        # Concatenate
        fused = torch.cat([pooled_a, pooled_b], dim=1) # (B, 1024)
        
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