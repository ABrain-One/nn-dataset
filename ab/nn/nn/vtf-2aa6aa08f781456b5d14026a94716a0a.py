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
# Net (Tri-Stream FPN with Cross-Attention)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "TriStream_FPN_CrossAttn"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.stored_dropout = dropout_prob

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global/semantic features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Good local/texture features, different inductive bias)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # Backbone C: MobileNetV2 (Lightweight, different receptive field)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # --- Placeholders for dynamic head construction ---
        self.fpn_head = None
        self.cross_attn = None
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
            
            # Probe C
            out_c = self.backbone_c(dummy)
            if out_c.dim() == 2:
                out_c = out_c.unsqueeze(-1).unsqueeze(-1)

            # Align B and C to 14x14 for FPN processing
            target_spatial = 14
            if out_b.shape[-1] != target_spatial:
                out_b = torch.nn.functional.interpolate(out_b, size=(target_spatial, target_spatial), mode='nearest')
            if out_c.shape[-1] != target_spatial:
                out_c = torch.nn.functional.interpolate(out_c, size=(target_spatial, target_spatial), mode='nearest')
            
            dim_b_spatial = out_b.shape[1]
            dim_c_spatial = out_c.shape[1]
            
            # Build FPN Head for Backbone B and C features
            # We will fuse B and C spatially, then use a lightweight CNN to refine, then pool.
            # Input: (B, dim_b_spatial + dim_c_spatial, 14, 14)
            
            # 1. Project B and C to a common channel dim (e.g., 64 each)
            self.b_adapter = nn.Conv2d(dim_b_spatial, 64, kernel_size=1, bias=False)
            self.c_adapter = nn.Conv2d(dim_c_spatial, 64, kernel_size=1, bias=False)
            
            # 2. Fuse B and C (concatenation -> 128 channels)
            # 3. Refine with a small CNN
            self.fpn_refiner = nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            dim_bc_fused = 128 # After GAP
            
            # Total fused dim before cross-attention
            total_dim = dim_a + dim_bc_fused
            
            # Cross-Attention Mechanism
            # We treat the fused features as a sequence of length 2 (A and BC) with dimension total_dim/2? 
            # No, let's treat them as two vectors: v_a (dim_a) and v_bc (dim_bc_fused).
            # Simple Cross-Attention: Q from A, K/V from BC? Or just a gated fusion.
            # Let's use a simple bilinear interaction or just a linear layer with attention weights.
            # To keep it simple and effective:
            # Attention: Compute attention weights for each stream based on the other.
            
            # Let's use a simple attention mechanism:
            # score_a = W_a * v_a, score_bc = W_bc * v_bc
            # weights = softmax([score_a, score_bc])
            
            self.attn_proj_a = nn.Linear(dim_a, 1)
            self.attn_proj_bc = nn.Linear(dim_bc_fused, 1)
            
            # Classifier
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.b_adapter, self.c_adapter, self.fpn_refiner, self.attn_proj_a, self.attn_proj_bc, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            # Initialize classifier bias to zero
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
        
        # 2. Local/Multi-scale features from Backbone B
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
        
        # 3. Local/Multi-scale features from Backbone C
        x_c = self.backbone_c(x)
        if x_c.dim() == 2:
            x_c = x_c.unsqueeze(-1).unsqueeze(-1)
        if x_c.shape[-1] != 14:
            x_c = torch.nn.functional.interpolate(x_c, size=(14, 14), mode='nearest')
            
        # Process B and C features
        x_b = self.b_adapter(x_b)
        x_c = self.c_adapter(x_c)
        
        # Fuse B and C
        x_bc = torch.cat([x_b, x_c], dim=1)
        x_bc = self.fpn_refiner(x_bc)
        f_bc = torch.nn.functional.adaptive_avg_pool2d(x_bc, (1, 1)).flatten(1)
        
        # 4. Attention Fusion
        # Compute attention scores
        score_a = self.attn_proj_a(f_a) # (B, 1)
        score_bc = self.attn_proj_bc(f_bc) # (B, 1)
        
        scores = torch.cat([score_a, score_bc], dim=1) # (B, 2)
        weights = torch.softmax(scores, dim=1) # (B, 2)
        
        # Apply weights
        w_a = weights[:, 0:1]
        w_bc = weights[:, 1:2]
        
        f_a_weighted = f_a * w_a
        f_bc_weighted = f_bc * w_bc
        
        # 5. Fuse by Concatenation
        fused = torch.cat([f_a_weighted, f_bc_weighted], dim=1)
        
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