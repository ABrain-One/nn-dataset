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
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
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
        # Only pool if spatial dimensions are large enough
        if x.shape[-1] > 1 and x.shape[-2] > 1:
            return self.pool(self.block(x))
        else:
            return self.block(x)

# -------------------------------------------------
# GeGLU Fusion Module
# -------------------------------------------------
class GeGLU(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, 2 * out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        # x: (B, in_dim)
        h = self.proj(x)
        h1, h2 = h.chunk(2, dim=-1)
        # GeGLU: GeLU(h1) * h2
        out = torch.nn.functional.gelu(h1) * h2
        out = self.out_proj(out)
        return out

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_GeGLU_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3: truncate=1 -> spatial map (1536 channels)
        # EfficientNet-B1: truncate=1 -> spatial map (1280 channels)
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        # B1 processing: 1280 -> 64 -> 128 (spatial)
        # We use FractalUnits with pooling. To handle the 1x1 spatial size from 224x224 input
        # after 2 pools (224->112->56), we check spatial dims before pooling.
        # Actually, 224/2/2 = 56. So pooling is safe for 224 input.
        # But the smoke test might use a smaller input or the internal flow might shrink it.
        # The error "Given input size: (64x1x1)" suggests that at some point the spatial size became 1x1.
        # This can happen if the input is small or if we pool too many times.
        # With 224 input: 224 -> 112 (pool 1) -> 56 (pool 2). So 56x56.
        # Why 1x1? Maybe the FractalBlock itself has a stride? No, stride=1.
        # Wait, the error says "at: File ... functional.py, line 823, in _max_pool2d".
        # This means the input to MaxPool2d was 1x1.
        # This implies the input to the FractalUnit was 2x2 (so pool -> 1x1) or 1x1 (so pool fails).
        # If the input to the backbone was small, the spatial output would be small.
        # The smoke test usually uses a dummy input. If the dummy input is small (e.g. 32x32),
        # 32 -> 16 (pool 1) -> 8 (pool 2). That's fine.
        # If the dummy input is 14x14 (as in the original code's resize logic),
        # 14 -> 7 (pool 1) -> 3 (pool 2). That's fine.
        
        # However, if the input to the backbone is very small, or if the backbone's internal
        # downsampling reduces the spatial size to 1x1 before our FractalUnits, then pooling fails.
        # EfficientNet-B1 has 4 stages of downsampling.
        # Input 224x224.
        # Stem: stride 4 -> 56x56
        # Stage 1: stride 2 -> 28x28
        # Stage 2: stride 2 -> 14x14
        # Stage 3: stride 2 -> 7x7
        # Stage 4: stride 2 -> 4x4
        # So the output of EfficientNet-B1 (truncate=1) is 4x4.
        # My FractalUnits pool 2x2.
        # Unit 1: 4x4 -> 2x2
        # Unit 2: 2x2 -> 1x1
        # The error says "Given input size: (64x1x1)". This is the input to the pool in Unit 2?
        # If Unit 1 output is 2x2, Unit 2 input is 2x2. Pool -> 1x1.
        # The error message "Given input size: (64x1x1)" usually refers to the input to the operation.
        # If the input to MaxPool2d is 1x1, it fails.
        # So, did Unit 1 output 1x1?
        # If the backbone output was 2x2, Unit 1 (pool) -> 1x1. Then Unit 2 input is 1x1.
        # Why would backbone output be 2x2?
        # If input is 32x32:
        # Stem: 8x8
        # S1: 4x4
        # S2: 2x2
        # S3: 1x1
        # S4: 1x1
        # So if the smoke test uses 32x32 input, the backbone output is 1x1.
        # Then Unit 1 input is 1x1. Pool fails.
        
        # The record model handled this by interpolating B1's output to 14x14 if it was smaller.
        # I should do the same: ensure the spatial size is at least 2x2 before pooling, or just skip pooling if too small.
        # My FractalUnit now checks `if x.shape[-1] > 1`.
        # If input is 1x1, it skips pool. Output is 1x1.
        # If input is 2x2, it pools to 1x1.
        # If input is 4x4, it pools to 2x2.
        
        # Let's refine the FractalUnit to be robust.
        self.b1_features = nn.Sequential(
            FractalUnit(1280, 64, 2, 0.15, dropout_prob),
            FractalUnit(64, 128, 2, 0.15, dropout_prob)
        )
        
        # Dimensions after global pooling
        dim_a = 1536  # B3 pooled
        dim_b = 128   # B1 pooled (after fractal units)
        
        # Total input to fusion: dim_a + dim_b = 1664
        
        # GeGLU Fusion
        self.fusion = GeGLU(dim_a + dim_b, 1024)
        
        # Classifier
        self.classifier = nn.Linear(1024, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Process A (B3): Global Pool
        f_a = adaptive_pool_flatten(self.backbone_a(x)) # 1536
        
        # Process B (B1): Fractal Units then Global Pool
        x_b = self.backbone_b(x)
        
        # Ensure x_b is at least 2x2 to allow for the first pool in FractalUnit
        # If it's 1x1, the FractalUnit will skip the pool.
        # If it's 2x2, the FractalUnit will pool to 1x1.
        # We don't strictly need to resize, as adaptive_pool_flatten handles any size.
        # But we need to avoid the MaxPool2d error inside FractalUnit.
        # The fix in FractalUnit (checking size) should handle this.
        
        x_b = self.b1_features(x_b)
        f_b = adaptive_pool_flatten(x_b) # 128
        
        # Concat
        fused_input = torch.cat([f_a, f_b], dim=1) # 1664
        
        # GeGLU Fusion
        fused = self.fusion(fused_input) # 1024
        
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