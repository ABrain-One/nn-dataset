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
# Net (Multi-Scale FPN Fusion with Gating)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_FPN_Gating"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Good texture/local features)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Dynamic Head Initialization ---
        # We need to probe the output dimensions of backbone_b to build the FPN head.
        # We will create a placeholder and fill it in infer_dimensions.
        self.fpn_head = None
        self.gate = None
        self.classifier = None
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        # Store dropout for use in head construction
        self.stored_dropout = float(self.pattern_dropout) if hasattr(self, 'pattern_dropout') else 0.1
        # Actually, let's just grab it from the constructor context if possible, or default.
        # Since we don't have direct access to prm in this method easily without storing it, 
        # let's assume the default 0.1 or re-fetch from a stored attribute if we had one.
        # For simplicity and robustness, we will use the dropout_prob from init if we stored it.
        # Let's store it in init.
        if not hasattr(self, 'stored_dropout'):
            self.stored_dropout = 0.1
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
            
            # Ensure spatial size is consistent (e.g., 14x14 for mid-level or 7x7 for final)
            # RegNetY_400MF typically outputs 7x7 for 224 input.
            # We will upsample to 14x14 to capture more local context before pooling.
            target_spatial = 14
            if out_b.shape[-1] != target_spatial:
                out_b = torch.nn.functional.interpolate(out_b, size=(target_spatial, target_spatial), mode='nearest')
            
            dim_b_spatial = out_b.shape[1] # Channels of B
            h_b, w_b = out_b.shape[2], out_b.shape[3]
            
            # Build FPN Head for Backbone B features
            # Input: (B, dim_b_spatial, 14, 14)
            # 1. Project to 128 channels
            # 2. Two 3x3 conv blocks with BN and GELU
            # 3. Global Average Pool -> (B, 128)
            
            self.fpn_adapter = nn.Conv2d(dim_b_spatial, 128, kernel_size=1, bias=False)
            
            self.fpn_block = nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            dim_b_fused = 128 # After GAP
            
            # Total fused dim
            total_dim = dim_a + dim_b_fused
            
            # Gating Mechanism: Learn to weight the two streams
            # Input: [f_a, f_b] -> Gate weights
            # Simple gating: sigmoid(Linear(concat)) -> (B, 2) weights
            self.gate = nn.Sequential(
                nn.Linear(total_dim, 64),
                nn.GELU(),
                nn.Linear(64, 2),
                nn.Softmax(dim=1)
            )
            
            # Classifier
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.fpn_adapter, self.fpn_block, self.gate, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            # Initialize gate bias to favor backbone A slightly? Or balanced?
            # Softmax output sums to 1. Let's start balanced.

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
        
        # Align spatial size to 14x14
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
            
        # Process with FPN Head
        x_b = self.fpn_adapter(x_b)
        x_b = self.fpn_block(x_b)
        f_b = torch.nn.functional.adaptive_avg_pool2d(x_b, (1, 1)).flatten(1)
        
        # 3. Gating Fusion
        # Concatenate for gate computation
        fused_input = torch.cat([f_a, f_b], dim=1)
        weights = self.gate(fused_input) # (B, 2)
        
        # Apply weights
        f_a_weighted = f_a * weights[:, 0:1]
        f_b_weighted = f_b * weights[:, 1:2]
        
        # 4. Fuse by Concatenation (preserves dimensionality and information)
        # The gate weights modulate the streams before they are combined.
        # We concatenate the weighted streams to maintain the full feature space
        # for the classifier, rather than summing which reduces dimensionality.
        fused = torch.cat([f_a_weighted, f_b_weighted], dim=1)
        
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