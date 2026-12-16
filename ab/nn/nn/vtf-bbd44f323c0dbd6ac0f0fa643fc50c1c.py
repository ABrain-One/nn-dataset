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
# Net (Gated Residual Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_GatedResidual"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # Dimensions
        dim_a = 1536
        dim_b = 1280
        
        # Fusion Dimension
        # We project both to a common dimension D to allow element-wise operations
        self.fusion_dim = 512
        
        # Projections
        self.proj_a = nn.Linear(dim_a, self.fusion_dim)
        self.proj_b = nn.Linear(dim_b, self.fusion_dim)
        
        # Gating Mechanism
        # Input: [f_a_proj, f_b_proj] -> 2 * D
        # Output: D (sigmoid gate)
        self.gate_fc = nn.Linear(2 * self.fusion_dim, self.fusion_dim)
        
        # Output Projection from D to Classifier Input
        # We keep the dimension D for the classifier, or expand it?
        # Let's keep it D for simplicity, or add a final FC.
        # The classifier will take D.
        
        # Layer Norm for stability
        self.ln_a = nn.LayerNorm(self.fusion_dim)
        self.ln_b = nn.LayerNorm(self.fusion_dim)
        
        self._init_params()
        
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
        # Initialize projections with small variance to preserve pretrained features initially
        nn.init.kaiming_uniform_(self.proj_a.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_a.bias)
        nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_b.bias)
        
        # Initialize gate to 0.5 (so sigmoid outputs 0.5)
        # To make sigmoid output 0.5, pre-activation should be 0.
        nn.init.zeros_(self.gate_fc.weight)
        nn.init.zeros_(self.gate_fc.bias)
        
        # Classifier init
        # (Classifier is created later in infer_dimensions)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Extract Pooled Features
        f_a = adaptive_pool_flatten(self.backbone_a(x)) # [B, 1536]
        f_b = adaptive_pool_flatten(self.backbone_b(x)) # [B, 1280]
        
        # 2. Project to Common Dimension
        h_a = self.proj_a(f_a) # [B, D]
        h_b = self.proj_b(f_b) # [B, D]
        
        # 3. Normalize
        h_a = self.ln_a(h_a)
        h_b = self.ln_b(h_b)
        
        # 4. Gated Fusion
        # Gate depends on both features
        gate_input = torch.cat([h_a, h_b], dim=1) # [B, 2D]
        gate = torch.sigmoid(self.gate_fc(gate_input)) # [B, D]
        
        # Gated Combination: g * h_a + (1 - g) * h_b
        # This allows the network to learn to trust one backbone over the other per-channel
        fused_gated = gate * h_a + (1 - gate) * h_b
        
        # 5. Residual Connection
        # Add the original projected features to maintain information flow
        # This is crucial for fast convergence in 1 epoch
        fused = fused_gated + h_a + h_b
        
        if is_probing:
            return fused
        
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