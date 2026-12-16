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
# Net (Dual Backbone + Fractal Refinement)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Dual_Backbone_Fractal_Refine"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone Selection ---
        # Model 1 (97.02%) uses EfficientNet-B3 + RegNet-Y-400MF.
        # Model 2 (97.00%) uses MNASNet-0.5 + EfficientNet-B3.
        # Model to improve (96.81%) uses EfficientNet-B3 + EfficientNet-B1 (weak diversity).
        
        # We select the two strongest, most distinct backbones from the top models:
        # 1. EfficientNet-B3: Strong, deep, SE blocks.
        # 2. RegNet-Y-400MF: Different bottleneck structure, good capacity.
        # This combination provides high diversity and strong features.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Fractal Refinement Stream ---
        # We apply a lightweight fractal refinement to the output of the RegNet backbone.
        # This mimics the "features" stream in Model 1, which applies FractalUnits to the output of one backbone.
        # Model 1 applies FractalUnits to the output of RegNet (backbone_b) and fuses with EfficientNet (backbone_a).
        # We replicate this structure but with a lighter, more targeted refiner to stay within param limits and improve efficiency.
        
        # RegNet-Y-400MF output channels: 1280 (standard for RegNet Y 400MF).
        # We will infer this dynamically to be safe.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0], dropout_prob)
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe backbone_b (RegNet) to get its output shape
            x_b = self.backbone_b(dummy)
            
            # Handle potential dimension variations
            if x_b.dim() == 2:
                x_b = x_b.unsqueeze(-1).unsqueeze(-1)
            
            if x_b.dim() == 4:
                ch_b = x_b.shape[1]
                h_b, w_b = x_b.shape[2], x_b.shape[3]
            else:
                ch_b = 1280 # Fallback
                h_b, w_b = 7, 7

            # Build a lightweight Fractal-like Refiner for Backbone B
            # We use a single FractalUnit with 2 columns, reducing channels to 64.
            # This adds ~1M params but provides a "tuned" view of the RegNet features.
            # We ensure the input spatial size is at least 2x2 for MaxPool2d(2).
            # If h_b or w_b is 1, we interpolate to 2x2 before the refiner.
            
            self.refiner_b = nn.Sequential()
            if h_b < 2 or w_b < 2:
                self.refiner_b.add_module("interp", nn.Upsample(size=(2, 2), mode='nearest'))
            
            # FractalUnit: in_ch -> 64, num_columns=2
            # This creates a small fractal block that refines the features.
            self.refiner_b.add_module("fractal", self._build_fractal_unit(ch_b, 64, 2, 0.15, dropout_prob))
            self.refiner_b.add_module("pool", nn.AdaptiveAvgPool2d((1, 1))) # Ensure 1x1 output
            
            # Probe dimensions for fusion
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            dim_a = f_a.shape[1]
            
            x_b_ref = self.refiner_b(x_b)
            f_b_ref = adaptive_pool_flatten(x_b_ref)
            dim_b_ref = f_b_ref.shape[1]
            
            dim_fused = dim_a + dim_b_ref

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _build_fractal_unit(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        # Lightweight Fractal Unit
        # We use a simplified version of the FractalBlock from the strong models.
        # For num_columns=2, depth=2.
        # Level 0: 2 blocks (in_ch -> out_ch)
        # Level 1: 1 block (out_ch -> out_ch)
        # This is a small, efficient refinement.
        
        blocks = nn.ModuleList()
        # Level 0
        level0 = nn.ModuleList()
        for j in range(num_columns):
            level0.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU()
            ))
        blocks.append(level0)
        
        # Level 1
        level1 = nn.ModuleList()
        for j in range(1): # Only 1 block in level 1 for num_columns=2
            level1.append(nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU()
            ))
        blocks.append(level1)
        
        return FractalBlockSimple(blocks, num_columns, loc_drop_prob, dropout_prob)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Stream 1: EfficientNet B3
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # Stream 2: RegNet Y 400MF + Fractal Refiner
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        
        f_b_ref = adaptive_pool_flatten(self.refiner_b(x_b))
        
        fused = torch.cat([f_a, f_b_ref], dim=1)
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

class FractalBlockSimple(nn.Module):
    def __init__(self, blocks, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.blocks = blocks
        self.num_columns = num_columns
        self.loc_drop_prob = loc_drop_prob
        self.dropout_prob = dropout_prob
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        outs = [x] * self.num_columns
        for level_block in self.blocks:
            # Ensure all inputs match the device and dtype of the first block's parameters
            # This fixes the "Input type ... and weight type ... should be the same" error
            # by casting inputs to the device/dtype of the weights when there is a mismatch.
            # We use the first module in the first block as a reference for device/dtype.
            ref_module = level_block[0]
            ref_weight = next(iter(ref_module.parameters()), None)
            if ref_weight is not None:
                target_device = ref_weight.device
                target_dtype = ref_weight.dtype
                # Only cast if there is a mismatch to avoid unnecessary copies
                if x.device != target_device or x.dtype != target_dtype:
                    x = x.to(device=target_device, dtype=target_dtype)
                # Also ensure the 'outs' list elements are cast if needed
                for i, o in enumerate(outs):
                    if o.device != target_device or o.dtype != target_dtype:
                        outs[i] = o.to(device=target_device, dtype=target_dtype)
            
            outs_i = [blk(inp) for blk, inp in zip(level_block, outs)]
            joined = torch.stack(outs_i, dim=0).mean(dim=0)
            outs[:len(level_block)] = [joined] * len(level_block)
        return self.dropout(outs[0])