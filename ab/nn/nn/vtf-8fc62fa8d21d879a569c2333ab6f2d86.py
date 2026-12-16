import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers (FIXED)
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
# AMP / Hyperparams (FIXED)
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Fractal Components (FIXED - keeping the structure)
# -------------------------------------------------
def drop_conv3x3_block(in_channels, out_channels, stride=1, padding=1, bias=False, dropout_prob=0.0):
    return nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.GELU(),
        nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
    )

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
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.block(x))

# -------------------------------------------------
# New Fusion: Cross-Attention & Gating
# -------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim_a, dim_b, dim_fused=256, num_heads=8):
        super().__init__()
        # Project to common dimension for attention
        self.proj_a = nn.Sequential(
            nn.Linear(dim_a, dim_fused),
            nn.GELU()
        )
        self.proj_b = nn.Sequential(
            nn.Linear(dim_b, dim_fused),
            nn.GELU()
        )
        
        # Cross Attention: A attends to B
        self.cross_attn = nn.MultiheadAttention(dim_fused, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim_fused)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim_fused, dim_fused * 2),
            nn.GELU(),
            nn.Linear(dim_fused * 2, dim_fused)
        )
        self.norm2 = nn.LayerNorm(dim_fused)
        
        # Gating mechanism for final fusion
        # We want to combine the "refined" A and "refined" B (or just A after attending to B)
        # Let's output a fused vector of dim_fused
        
        # Initialize weights carefully for 1-epoch convergence
        # Linear layers in proj should be small init
        
        # The classifier will take the output of this module.
        
    def forward(self, feat_a, feat_b):
        # feat_a: (B, dim_a)
        # feat_b: (B, dim_b)
        
        # Project to dim_fused
        z_a = self.proj_a(feat_a) # (B, dim_fused)
        z_b = self.proj_b(feat_b) # (B, dim_fused)
        
        # Reshape for MHA: (B, 1, dim_fused)
        # Query from A, Key/Value from B
        q = z_a.unsqueeze(1) # (B, 1, dim_fused)
        k = z_b.unsqueeze(1) # (B, 1, dim_fused)
        v = z_b.unsqueeze(1) # (B, 1, dim_fused)
        
        # Cross Attention
        attn_out, _ = self.cross_attn(q, k, v) # (B, 1, dim_fused)
        attn_out = attn_out.squeeze(1) # (B, dim_fused)
        
        # Residual + Norm
        x = self.norm1(z_a + attn_out)
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        # We can also incorporate B directly via gating if needed, 
        # but cross-attention already mixes info. 
        # To keep it simple and effective, let's just output this refined A.
        # Or maybe average with B?
        # Let's stick to the refined A which has absorbed B's context.
        
        return x

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Cross_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # We need spatial features from B to potentially use more advanced fusion, 
        # but for the Cross-Attention on vectors, we just need pooled vectors.
        # However, the record used spatial B. Let's stick to pooled vectors for both 
        # to ensure the "Cross-Attention" operates on the global context effectively, 
        # OR we can use the spatial B features passed through the Fractal units 
        # and pool them, then cross-attend.
        
        # Let's keep the Fractal units for B to extract a rich feature vector, 
        # but replace the simple concatenation with Cross-Attention.
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # B1 features: We will extract the spatial map, pass through Fractal units 
        # (as in record), and then pool to a vector.
        self.features = nn.Sequential()
        curr_ch = 1280
        channels = [64 * (2 ** i) for i in range(2)]
        for i, out_ch in enumerate(channels):
            self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, dropout_prob))
            curr_ch = out_ch
        final_b_channels = channels[-1] # 128
        
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # We need to know the dimensions of the pooled features to initialize the Fusion.
        # B3 pooled: 1536
        # B1 after Fractal: 128 (pooled from spatial map)
        
        # We will infer dimensions dynamically to be safe, but we can guess.
        # Let's create the Fusion module after inferring.
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            f_a_raw = self.backbone_a(dummy)
            f_a = adaptive_pool_flatten(f_a_raw)
            dim_a = f_a.shape[1]
            
            # Probe B
            f_b_raw = self.backbone_b(dummy)
            if f_b_raw.dim() == 2:
                f_b_raw = f_b_raw.unsqueeze(-1).unsqueeze(-1)
            if f_b_raw.shape[-1] < 14:
                f_b_raw = torch.nn.functional.interpolate(f_b_raw, size=(14,14), mode='nearest')
            f_b_spatial = self.features(f_b_raw)
            f_b = adaptive_pool_flatten(f_b_spatial)
            dim_b = f_b.shape[1]
            
            # Initialize Fusion
            # We project to 256 dims for attention.
            self.fusion = CrossAttentionFusion(dim_a, dim_b, dim_fused=256, num_heads=8).to(self.device)
            
            # Probe Fusion Output
            fused = self.fusion(f_a, f_b)
            dim_fused = fused.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self._init_params()
        self.train()

    def _init_params(self):
        # Initialize Fusion params
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        for m in self.features.modules():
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
        
        # A: EfficientNet-B3 (Pooled)
        f_a_raw = self.backbone_a(x)
        f_a = adaptive_pool_flatten(f_a_raw)
        
        # B: EfficientNet-B1 (Spatial -> Fractal -> Pooled)
        x_bf = self.backbone_b(x)
        if x_bf.dim() == 2:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
            
        f_b_spatial = self.features(x_bf)
        f_b = adaptive_pool_flatten(f_b_spatial)
        
        # Fusion: Cross-Attention
        fused = self.fusion(f_a, f_b)
        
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