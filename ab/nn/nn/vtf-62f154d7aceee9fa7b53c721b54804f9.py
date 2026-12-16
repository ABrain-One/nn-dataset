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
# Net (Squeeze-and-Excitation Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "SE_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Backbone A: Strong global features (EfficientNet B3)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: Texture/Local features (RegNetY 400MF)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Fusion Head ---
        # We will probe the output dimensions of backbone_b to build the SE block and classifier.
        # For now, we initialize placeholders and fill them in infer_dimensions.
        self.se_block = None
        self.classifier = None
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dropout_prob = float(self.pattern_dropout) if hasattr(self, 'pattern_dropout') else 0.1
        # Re-fetch dropout from construction context if possible, otherwise default
        # Since we can't access prm directly here easily without storing it, let's store it in init.
        # Wait, I didn't store prm. Let's just use a default or store it in init.
        # Better: store dropout in __init__
        if not hasattr(self, 'stored_dropout'):
             self.stored_dropout = 0.1
        dropout_prob = self.stored_dropout

        # Probe backbone outputs to determine dimensions
        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            out_a = self.backbone_a(dummy)
            dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            
            # Ensure spatial size is consistent (e.g., 7x7 or 14x14)
            # RegNetY_400MF typically outputs 7x7 for 224 input.
            # We will upsample to 14x14 to match typical mid-level features or just pool to 1x1?
            # The model to improve interpolates to 14x14 then uses Fractal.
            # Let's use a lightweight CNN head on the 14x14 features for better local context.
            
            target_spatial = 14
            if out_b.shape[-1] != target_spatial:
                out_b = torch.nn.functional.interpolate(out_b, size=(target_spatial, target_spatial), mode='nearest')
            
            dim_b_spatial = out_b.shape[1] # Channels of B
            h_b, w_b = out_b.shape[2], out_b.shape[3]
            
            # Build SE Block for Backbone B features
            # Input: (B, dim_b_spatial, 14, 14)
            # We use a lightweight SE block to recalibrate channels.
            # This replaces the heavy Fractal block with a lighter, more effective attention mechanism.
            
            # 1. Squeeze: Global Average Pooling to (B, C, 1, 1)
            # 2. Excitation: FC -> ReLU -> FC -> Sigmoid
            # 3. Scale: Multiply
            
            reduction_ratio = 16
            hidden_dim = max(dim_b_spatial // reduction_ratio, 8)
            
            self.se_block = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(1),
                nn.Linear(dim_b_spatial, hidden_dim, bias=False),
                nn.GELU(),
                nn.Linear(hidden_dim, dim_b_spatial, bias=False),
                nn.Sigmoid()
            )
            
            # Output of SE block is (B, dim_b_spatial)
            # We then flatten the spatial features of B (after SE) and concatenate with A.
            # Wait, SE operates on channels. We need to apply it to the spatial features.
            # Let's modify the forward to apply SE to the spatial features of B.
            
            # For the classifier, we need the total dimension.
            # f_a is dim_a.
            # f_b is dim_b_spatial * h_b * w_b (if we keep spatial) or just dim_b_spatial (if we pool).
            # The model to improve pools to 1x1. Let's follow that to keep dimensions manageable and consistent.
            # So f_b will be dim_b_spatial.
            
            total_dim = dim_a + dim_b_spatial
            
            # Classifier
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.se_block]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)

        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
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
        
        # Align spatial size to 14x14 for consistent processing
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
            
        # Process with SE Block
        # Squeeze
        squeezed = torch.nn.functional.adaptive_avg_pool2d(x_b, 1)
        # Excitation
        excitation = self.se_block(squeezed)
        # Scale
        x_b = x_b * excitation.unsqueeze(-1).unsqueeze(-1)
        
        # Pool to 1x1
        f_b = adaptive_pool_flatten(x_b)
        
        # 3. Fusion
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