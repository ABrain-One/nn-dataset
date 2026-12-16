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
# Generated Conv Block (Crucial Fix)
# -------------------------------------------------
def drop_conv3x3_block(in_channels, out_channels, stride=1, padding=1, bias=False, dropout_prob=0.0):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias),
        nn.BatchNorm2d(out_channels),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
    )

# -------------------------------------------------
# Fractal Components (Using drop_conv3x3_block)
# -------------------------------------------------
class FractalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.num_columns = int(num_columns)
        depth = 2 ** max(self.num_columns - 1, 0)
        blocks = []
        for i in range(depth):
            level = nn.ModuleList()
            for j in range(self.num_columns):
                if (i + 1) % (2 ** j) == 0:
                    in_ch_ij = in_channels if (i + 1 == 2 ** j) else out_channels
                    level.append(drop_conv3x3_block(in_ch_ij, out_channels, dropout_prob=dropout_prob))
            blocks.append(level)
        self.blocks = nn.ModuleList(blocks)
        self.use_checkpoint_per_subblock = False

    def forward(self, x):
        outs = [x] * self.num_columns
        for level_block in self.blocks:
            outs_i = [blk(inp) for blk, inp in zip(level_block, outs)]
            joined = torch.stack(outs_i, dim=0).mean(dim=0)
            outs[:len(level_block)] = [joined] * len(level_block)
        return outs[0]

class FractalUnit(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.block(x)
        # Ensure spatial dimensions are at least 2x2 before pooling to avoid 0x0 output
        if out.shape[2] < 2 or out.shape[3] < 2:
            # Pad to ensure minimum size if necessary, though adaptive pool in caller handles final size
            # But MaxPool2d(2) on 1x1 is invalid. We use adaptive pool instead of fixed max pool here for robustness.
            return torch.nn.functional.adaptive_max_pool2d(out, (1, 1))
        return self.pool(out)

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Triple_Parallel_Fractal_Head"
        self.use_amp = prm.get("use_amp", False)
        self.dropout_prob = float(prm.get('dropout', 0.2))

        # --- Filled by Generator ---
        # Backbone A: EfficientNet B3 (Strong, ~12M)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNet Y 400MF (Different architecture family, ~2.2M)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)
        
        # Backbone C: MobileNet V2 (Lightweight, ~2.3M)
        self.backbone_c = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # Fractal Head on Backbone A features (1536 channels)
        # We will determine input channels dynamically in infer_dimensions
        # For now, we define the structure.
        self.features = nn.Sequential()
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            # Use a sufficiently large dummy input to ensure spatial dimensions don't vanish
            # The actual input is 256x256. EfficientNet B3 with 256x256 input:
            # Stem: 256 -> 128
            # Stage 1: 128 -> 64
            # Stage 2: 64 -> 32
            # Stage 3: 32 -> 16
            # Stage 4: 16 -> 8
            # Stage 5: 8 -> 4
            # So output is 4x4.
            # If we use 224x224:
            # Stem: 224 -> 112
            # Stage 1: 112 -> 56
            # Stage 2: 56 -> 28
            # Stage 3: 28 -> 14
            # Stage 4: 14 -> 7
            # Stage 5: 7 -> 3 (since stride 2 on 7 gives 3.5 -> 3)
            # So output is 3x3.
            # Using 224 is safe for 3x3. Using 256 is safe for 4x4.
            # Let's use 256 to match actual training size and ensure 4x4.
            dummy = torch.zeros(1, C, 256, 256).to(self.device)
            
            # Probe Backbone A to get feature dimension
            out_a = self.backbone_a(dummy)
            if out_a.dim() == 4:
                dim_a = out_a.shape[1]
            else:
                dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe Backbone B
            out_b = self.backbone_b(dummy)
            dim_b = adaptive_pool_flatten(out_b).shape[1]
            
            # Probe Backbone C
            out_c = self.backbone_c(dummy)
            dim_c = adaptive_pool_flatten(out_c).shape[1]
            
            # Build Fractal Head for Backbone A
            # Input: dim_a (1536 for B3)
            # Output: 128
            # We use 2 units: 1536->64, 64->128?
            # Or just 1536->128.
            # Model 1 used 440->64->128.
            # If dim_a is 1536, 1536->128 is a big drop.
            # Let's do 1536 -> 128 in one FractalUnit? 
            # FractalUnit expects in_channels, out_channels.
            # Let's use 1536 -> 128.
            
            self.features = nn.Sequential()
            curr_ch = dim_a
            channels = [64, 128]
            for i, out_ch in enumerate(channels):
                self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, self.dropout_prob))
                curr_ch = out_ch
            
            dim_f = curr_ch # 128

            # Total fused dimension
            dim_fused = dim_a + dim_b + dim_c + dim_f
            
            # Classifier
            self.classifier = nn.Linear(dim_fused, num_classes)
            
            # Initialize new params
            self._init_params()

        self.train()

    def _init_params(self):
        for m in self.features.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        # Classifier init
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Feature A: EfficientNet B3
        out_a = self.backbone_a(x)
        if out_a.dim() == 4:
            f_a = adaptive_pool_flatten(out_a)
        else:
            f_a = adaptive_pool_flatten(out_a)
            
        # Feature B: RegNet Y 400MF
        out_b = self.backbone_b(x)
        f_b = adaptive_pool_flatten(out_b)
        
        # Feature C: MobileNet V2
        out_c = self.backbone_c(x)
        f_c = adaptive_pool_flatten(out_c)
        
        # Feature F: Fractal Head on A
        # out_a is 4D (B, C, H, W)
        f_f = adaptive_pool_flatten(self.features(out_a))
        
        fused = torch.cat([f_a, f_b, f_c, f_f], dim=1)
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