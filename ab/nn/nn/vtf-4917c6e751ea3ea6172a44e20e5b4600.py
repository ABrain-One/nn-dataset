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
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_drop_prob, dropout_prob):
        super().__init__()
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.block(x))

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Filled by Generator ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # New: Cross-Attention Fusion Module
        # B3 output is [B, 1536, 7, 7]. B1 output is [B, 1280, 7, 7].
        # We project both to a common dimension (e.g. 256) for attention.
        # Q from B3, K/V from B1.
        self.q_proj = nn.Conv2d(1536, 256, kernel_size=1, bias=False)
        self.kv_proj = nn.Conv2d(1280, 256, kernel_size=1, bias=False)
        
        # Residual projection for the output of the attention block
        self.out_proj = nn.Conv2d(256, 1280, kernel_size=1, bias=False)
        
        # We keep the fractal features for B1's original pooled vector path? 
        # No, let's replace the B1 path entirely with this spatial fusion.
        # The fused spatial map (1280 channels) will be passed through a small refinement block 
        # to ensure it is suitable for pooling, or we can just pool it directly.
        # To respect the "Fractal" spirit and keep params low, let's use a simple 1x1 conv + GELU + Pool.
        # Actually, let's use the existing FractalUnit but adapted for the fused map?
        # The fused map is 1280 channels. The original B1 map was 1280 channels.
        # So we can reuse the same FractalUnit structure if we want, but it might be overkill.
        # Let's just use a simple refinement: Conv 1x1 -> GELU -> AdaptiveAvgPool.
        # Wait, the original code had `self.features` which took 1280 -> 128 -> 256.
        # Let's keep a similar capacity for the B1 branch to ensure it learns.
        # Let's create a `refine_b` module that takes the fused 1280-channel map, 
        # processes it slightly, and outputs a vector.
        
        self.refine_b = nn.Sequential(
            nn.Conv2d(1280, 256, kernel_size=1, bias=False),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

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
        # Initialize new projection layers
        nn.init.kaiming_uniform_(self.q_proj.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.kv_proj.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.out_proj.weight, a=np.sqrt(5))
        for m in self.refine_b.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Extract spatial feature maps from backbones
        # B3 (efficientnet_b3) output is [B, 1536, 7, 7] (before pooling)
        # B1 (efficientnet_b1) output is [B, 1280, 7, 7] (before pooling)
        x_a = self.backbone_a(x)
        x_b = self.backbone_b(x)
        
        # Ensure spatial dimensions are consistent (7x7) for attention
        # They should already be 7x7 for standard 224/256 inputs, but let's be safe.
        if x_a.shape[-2:] != (7, 7):
            x_a = torch.nn.functional.interpolate(x_a, size=(7, 7), mode='bilinear', align_corners=False)
        if x_b.shape[-2:] != (7, 7):
            x_b = torch.nn.functional.interpolate(x_b, size=(7, 7), mode='bilinear', align_corners=False)

        # 2. Cross-Attention Fusion
        # Q from A (B3), K/V from B (B1)
        q = self.q_proj(x_a) # [B, 256, 7, 7]
        kv = self.kv_proj(x_b) # [B, 256, 7, 7]
        
        B, C, H, W = q.shape
        N = H * W # 49
        
        # Reshape to [B, N, C] for attention
        q_flat = q.flatten(2).transpose(1, 2)
        kv_flat = kv.flatten(2).transpose(1, 2)
        
        # Attention: Q from A, K/V from B
        # Scale factor
        scale = C ** 0.5
        attn_scores = torch.bmm(q_flat, kv_flat.transpose(1, 2)) / scale # [B, N, N]
        attn_weights = torch.softmax(attn_scores, dim=-1)
        
        # Weighted sum of B1 features
        attn_out = torch.bmm(attn_weights, kv_flat) # [B, N, C]
        
        # Reshape back to [B, C, H, W]
        attn_out = attn_out.transpose(1, 2).reshape(B, C, H, W)
        
        # Project back to 1280 channels to match B1's original channel count
        fused_map = self.out_proj(attn_out) # [B, 1280, 7, 7]
        
        # 3. Pooling and Fusion
        # Pool the fused attention features (B1 refined by B3)
        f_bf = self.refine_b(fused_map).flatten(1)
        
        # Pool the original B3 features (Global Context)
        f_a = adaptive_pool_flatten(x_a)
        
        fused = torch.cat([f_a, f_bf], dim=1)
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