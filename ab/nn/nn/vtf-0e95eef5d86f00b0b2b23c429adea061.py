import torch
import torch.nn as nn
import torch.nn.functional as F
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
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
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
# Net (Dual-Backbone Fusion with Cross-Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_Backbone_CrossAttention"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Branch A: EfficientNet B2 (Strong global features)
        self.backbone_a = TorchVision("efficientnet_b2", in_channels=3).to(device)

        # Branch B: RegNet Y 800MF (Different architecture, strong features)
        self.backbone_b = TorchVision("regnet_y_800mf", in_channels=3).to(device)

        # Determine feature dimensions dynamically
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        
        # Cross-Attention Module
        # Input: Fused vector (dim_a + dim_b)
        # We project to a common dimension for attention
        self.attn_dim = 256
        self.q_proj = nn.Linear(self.fused_dim, self.attn_dim)
        self.k_proj = nn.Linear(self.fused_dim, self.attn_dim)
        self.v_proj = nn.Linear(self.fused_dim, self.attn_dim)
        self.attn_dropout = nn.Dropout(dropout_prob)
        
        # Fusion Head
        self.fusion_head = nn.Sequential(
            nn.Linear(self.fused_dim + self.attn_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            
            self.fused_dim = f_a.shape[1] + f_b.shape[1]
            
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f'Expected 4D/5D input, got {tuple(x.shape)}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        fused = torch.cat([f_a, f_b], dim=1)
        
        # Cross-Attention
        # Ensure 3D shape for bmm (Batch, 1, Dim)
        q = self.q_proj(fused).unsqueeze(1)
        k = self.k_proj(fused).unsqueeze(1)
        v = self.v_proj(fused).unsqueeze(1)
        
        attn_weights = torch.bmm(q, k.transpose(1, 2)) / (self.attn_dim ** 0.5)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        attn_out = torch.bmm(attn_weights, v).squeeze(1)
        
        final_input = torch.cat([fused, attn_out], dim=1)
        return self.fusion_head(final_input)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        # Differential Learning Rates
        # Backbones: Lower LR to preserve pretrained features
        # Attention & Head: Higher LR to learn fusion quickly
        params_backbones = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        params_head = list(self.q_proj.parameters()) + list(self.k_proj.parameters()) + list(self.v_proj.parameters()) + list(self.fusion_head.parameters())

        param_groups = [
            {"params": params_backbones, "lr": lr * 0.1},
            {"params": params_head, "lr": lr}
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
        
        # Cosine-like schedule within the epoch
        # Estimate total steps
        # CIFAR-10 has 50k images. Batch size is handled by framework, but we can estimate if needed.
        # Since we don't know batch size exactly in learn (it's in prm but not passed here directly in signature, though we can access it if stored), 
        # let's just use a simple step-based decay or constant. 
        # Actually, let's use a simple linear decay to 0.1 * lr over the epoch.
        # We need to know the number of steps. 
        # Let's assume standard CIFAR-10 size (50000).
        # If batch is 32, steps ~ 1562.
        
        try:
            # Get batch size from the first batch to estimate steps
            first_batch = next(train_iter)
            inputs, labels = first_batch
            batch_size = inputs.size(0)
            total_images = 50000 # CIFAR-10 standard
            total_steps = total_images // batch_size
            
            # Put the first batch back? No, we just process it.
            # We need to handle the iterator carefully.
            # Let's just use a fixed schedule based on a reasonable estimate or just constant LR.
            # Constant LR is safer if we don't know the exact dataset size or if the iterator is not seekable.
            # Let's stick to constant LR for robustness, as the strong models did.
            
            # Process the first batch we already fetched
            inputs = inputs.to(self.device).float()
            labels = labels.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast_ctx(enabled=self.use_amp):
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
                
            if torch.isfinite(loss):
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
            
            # Process the rest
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