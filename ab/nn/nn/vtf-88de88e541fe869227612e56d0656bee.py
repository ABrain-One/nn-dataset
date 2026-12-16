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
# Net (Dual-Stream Feature Pyramid with Cross-Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "DualStream_FPN_CrossAtt"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.stored_dropout = dropout_prob

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global/semantic, high capacity)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Lightweight, different inductive bias, good local texture)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Head Initialization ---
        # We need to probe the output dimensions to build the fusion head.
        self.fusion_head = None
        self.classifier = None
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dropout_prob = self.stored_dropout

        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            out_a = self.backbone_a(dummy)
            dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            # Align B to 14x14
            if out_b.shape[-1] != 14:
                out_b = torch.nn.functional.interpolate(out_b, size=(14, 14), mode='nearest')
            dim_b_spatial = out_b.shape[1]

            # --- Build Fusion Head ---
            # 1. Project B to a common channel dimension (e.g., 128)
            self.proj_b = nn.Conv2d(dim_b_spatial, 128, kernel_size=1, bias=False)
            
            # 2. Project A to a common channel dimension (e.g., 128) for attention
            self.proj_a = nn.Linear(dim_a, 128)
            
            # 3. Cross-Attention between A (global) and B (local)
            #    Query from B (local), Key/Value from A (global)
            #    This allows local features to be modulated by global context
            self.cross_attn = nn.MultiheadAttention(128, num_heads=4, dropout=dropout_prob, batch_first=True)
            
            # 4. Refine the fused B features with a small CNN
            #    Input: (B, 128, 14, 14)
            #    Output: (B, 128, 7, 7) -> Flatten to 6272
            self.refiner = nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            dim_b_fused = 128 * 7 * 7 # 6272
            
            # 5. Final Fusion with A
            total_dim = dim_a + dim_b_fused
            
            # 6. Classifier
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.proj_b, self.proj_a, self.cross_attn, self.refiner, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            nn.init.zeros_(self.classifier.bias)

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
        
        # 1. Global features from Backbone A
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Local features from Backbone B
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
        x_b = self.proj_b(x_b) # (B, 128, 14, 14)
        
        # 3. Cross-Attention
        #    Reshape to (B, L, C) for MultiheadAttention
        B, C, H, W = x_b.shape
        x_b_seq = x_b.flatten(2).transpose(1, 2) # (B, 196, 128)
        
        # Query from B, Key/Value from A (global context)
        # A is (B, dim_a), we need to expand it to (B, 1, dim_a) or similar for attention
        # Actually, MultiheadAttention expects (B, L, E).
        # Let's treat A as a single token (L=1) or expand it.
        # Better: Use A as the Value/Key source.
        # Key/Value: f_a (B, dim_a) -> (B, 1, dim_a)
        # Query: x_b_seq (B, 196, 128)
        # But dimensions must match. dim_a is likely 1536, 128 is 128.
        # We need to project A to 128 channels first.
        
        # Project A to 128 channels
        f_a_proj = self.proj_a(f_a) # (B, 128) -> (B, 1, 128)
        f_a_seq = f_a_proj.unsqueeze(1)
        
        attn_out, _ = self.cross_attn(query=x_b_seq, key=f_a_seq, value=f_a_seq)
        # Reshape back to (B, C, H, W)
        attn_out = attn_out.transpose(1, 2).reshape(B, C, H, W)
        
        # Add residual connection from B
        x_fused_b = x_b + attn_out
        
        # 4. Refine
        x_fused_b = self.refiner(x_fused_b)
        f_b = x_fused_b.flatten(1)
        
        # 5. Final Fusion
        fused = torch.cat([f_a, f_b], dim=1)
        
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