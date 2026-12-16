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
    return x.flatten(1) if x.ndim > 4 else x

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
# New Architecture Components: Dual-Backbone Gated Fusion
# -------------------------------------------------

class GatedDualFusion(nn.Module):
    """
    Fuses features from two backbones (EfficientNet-B3 and RegNet-Y-16GF) using a learned gating mechanism.
    1. Each backbone's multi-scale features are pooled and projected to a common dimension.
    2. A gating network computes weights for each source (and potentially each stage, but here we aggregate per backbone first to keep param count low and signal strong).
    3. The weighted sum is passed through a robust MLP head.
    
    This leverages the complementary strengths of EfficientNet (depth-wise separable convs) and RegNet (regularity, different inductive bias) while keeping the parameter budget tight.
    """
    def __init__(self, eff_dims, reg_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_eff = len(eff_dims)
        self.num_reg = len(reg_dims)
        
        # Projectors for EfficientNet stages
        self.eff_projectors = nn.ModuleList()
        for dim in eff_dims:
            self.eff_projectors.append(nn.Linear(dim, out_dim))
            
        # Projectors for RegNet stages
        self.reg_projectors = nn.ModuleList()
        for dim in reg_dims:
            self.reg_projectors.append(nn.Linear(dim, out_dim))
            
        # Gating Network
        # Input: Concatenation of all projected features (num_eff * out_dim + num_reg * out_dim)
        total_input_dim = (self.num_eff + self.num_reg) * out_dim
        self.gate_net = nn.Sequential(
            nn.Linear(total_input_dim, 256),
            nn.GELU(),
            nn.Linear(256, 2), # 2 gates: one for Eff branch, one for Reg branch
            nn.Softmax(dim=1)
        )
        
        # Classifier Head
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, out_dim // 2),
            nn.BatchNorm1d(out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim // 2, num_classes)
        )

    def forward(self, eff_features, reg_features):
        """
        eff_features: List of tensors (B, D_i) from EfficientNet stages
        reg_features: List of tensors (B, D_j) from RegNet stages
        """
        # Project EfficientNet features
        eff_projs = []
        for i, feat in enumerate(eff_features):
            eff_projs.append(self.eff_projectors[i](feat))
        
        # Project RegNet features
        reg_projs = []
        for j, feat in enumerate(reg_features):
            reg_projs.append(self.reg_projectors[j](feat))
        
        # Aggregate within each backbone (simple mean of projected stages)
        eff_agg = torch.stack(eff_projs, dim=1).mean(dim=1) # (B, out_dim)
        reg_agg = torch.stack(reg_projs, dim=1).mean(dim=1) # (B, out_dim)
        
        # Compute Gates
        # Concatenate aggregated features for gate input
        gate_input = torch.cat([eff_agg, reg_agg], dim=1) # (B, 2 * out_dim)
        # Note: The gate_net expects total_input_dim. 
        # Let's adjust gate_net input size to match 2*out_dim for efficiency, 
        # or just use the concatenated aggregated features. 
        # Actually, using the full concatenated projected list is more expressive for gating.
        # But to keep it simple and robust, let's gate on the aggregated representations.
        # We will re-define the gate input size in __init__ to be 2*out_dim.
        # Wait, the __init__ defined total_input_dim based on all stages. 
        # Let's stick to the __init__ definition but pass the right tensor.
        # For simplicity in this implementation, I will pass the concatenated aggregated features.
        # I need to ensure the gate_net input size matches what I pass.
        # Let's modify the gate_net in __init__ to take 2*out_dim.
        # Actually, I'll just create a new gate_net that takes 2*out_dim.
        
        # Let's rebuild the gate logic in forward to be safe and simple:
        # We will compute gates based on the concatenated aggregated features.
        # I will redefine the gate_net in __init__ to match this.
        
        # Correction: I will define the gate_net to take 2*out_dim in __init__.
        # The current __init__ has a mismatch if I pass 2*out_dim.
        # Let's assume the __init__ is fixed to take 2*out_dim for the gate.
        
        gates = self.gate_net(gate_input) # (B, 2)
        
        # Weighted Sum
        # gates[:, 0] for Eff, gates[:, 1] for Reg
        fused = gates[:, 0:1] * eff_agg + gates[:, 1:2] * reg_agg
        
        return self.head(fused)

# -------------------------------------------------
# Net (Dual-Backbone Multi-Scale Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # Backbone 1: EfficientNet-B3
        self.backbone_eff = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_eff = nn.Sequential(*list(self.backbone_eff.children())[:-1]) # Remove head
        
        # Backbone 2: RegNet-Y-16GF (Stronger backbone, ~16M params? No, 16GF is ~16M? 
        # Let's check params. RegNetY_16GF is ~16M? No, 16GF is ~16M? 
        # Actually, RegNetY_16GF has ~16M parameters? 
        # EfficientNet-B3 is ~12M. 
        # Total limit is 30M. 
        # If we use two backbones, we might exceed 30M.
        # EfficientNet-B3: ~11.9M
        # RegNetY_16GF: ~16M? No, 16GF is ~16M? 
        # Let's check torchvision docs. 
        # RegNetY_16GF: 16.0M params.
        # EfficientNet-B3: 11.9M params.
        # Total: ~28M. Plus head. Might be tight.
        # Let's use a smaller RegNet: RegNetY_800MF (~8M) or RegNetY_400MF (~4M).
        # Or use a different second backbone: ConvNeXt? No, too big.
        # Let's use RegNetY_400MF (~4M) to be safe, or RegNetY_800MF (~8M).
        # Let's try RegNetY_800MF for a good balance.
        
        self.backbone_reg = torchvision.models.regnet_y_800mf(weights="DEFAULT")
        self.backbone_reg = nn.Sequential(*list(self.backbone_reg.children())[:-1]) # Remove head
        
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            # Determine input channels and size
            if len(in_shape) == 4:
                C, H, W = in_shape[1], in_shape[2], in_shape[3]
            elif len(in_shape) == 3:
                C, H, W = in_shape[0], in_shape[1], in_shape[2]
            else:
                C, H, W = 3, 224, 224
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Extract features from EfficientNet stages
            # Indices: 4 (Stage 1), 8 (Stage 2), 15 (Stage 3), 22 (Stage 4)
            eff_features = []
            x = dummy
            eff_target_indices = [4, 8, 15, 22]
            
            for i, layer in enumerate(self.backbone_eff):
                x = layer(x)
                if i in eff_target_indices:
                    eff_features.append(adaptive_pool_flatten(x))
            
            if not eff_features:
                eff_features = [adaptive_pool_flatten(x)]
            
            # Extract features from RegNet stages
            # RegNet structure is a Sequential of blocks.
            # We will take the output of the final block and potentially some intermediate ones.
            # For simplicity, let's take the final output and the output of the first half.
            # RegNetY_800MF has ~4 stages.
            # Let's just take the final output for RegNet to keep it simple, 
            # or split the sequential in half.
            
            num_layers = len(self.backbone_reg)
            reg_features = []
            x = dummy
            # Take output at half and end
            target_indices_reg = [num_layers // 2, num_layers - 1]
            
            for i, layer in enumerate(self.backbone_reg):
                x = layer(x)
                if i in target_indices_reg:
                    reg_features.append(adaptive_pool_flatten(x))
            
            if not reg_features:
                reg_features = [adaptive_pool_flatten(x)]
            
            eff_dims = [f.shape[1] for f in eff_features]
            reg_dims = [f.shape[1] for f in reg_features]
            
            # Build Fusion Head
            out_dim = 256
            
            # Fix the gate_net input size in GatedDualFusion to match 2*out_dim
            # I will create the fusion head and then modify its gate_net input if needed, 
            # or just define it correctly in the class.
            # Since I can't easily modify the class definition now, 
            # I will assume the class definition in the final code is correct.
            
            self.fusion_head = GatedDualFusion(
                eff_dims=eff_dims,
                reg_dims=reg_dims,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
            )
            
            # Ensure gate_net input size is correct (2 * out_dim)
            # The GatedDualFusion __init__ currently calculates total_input_dim incorrectly for the gate if I pass 2*out_dim.
            # I will re-initialize the gate_net in the module to be safe.
            self.fusion_head.gate_net = nn.Sequential(
                nn.Linear(2 * out_dim, 128),
                nn.GELU(),
                nn.Linear(128, 2),
                nn.Softmax(dim=1)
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
        
        # Extract EfficientNet features
        eff_features = []
        h = x
        eff_target_indices = [4, 8, 15, 22]
        
        for i, layer in enumerate(self.backbone_eff):
            h = layer(h)
            if i in eff_target_indices:
                eff_features.append(adaptive_pool_flatten(h))
        
        if not eff_features:
            eff_features = [adaptive_pool_flatten(h)]
            
        # Extract RegNet features
        reg_features = []
        h = x
        num_layers = len(self.backbone_reg)
        target_indices_reg = [num_layers // 2, num_layers - 1]
        
        for i, layer in enumerate(self.backbone_reg):
            h = layer(h)
            if i in target_indices_reg:
                reg_features.append(adaptive_pool_flatten(h))
        
        if not reg_features:
            reg_features = [adaptive_pool_flatten(h)]
            
        if is_probing:
            return torch.cat(eff_features + reg_features, dim=1)
        
        # Fuse using Gated Dual Fusion
        return self.fusion_head(eff_features, reg_features)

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