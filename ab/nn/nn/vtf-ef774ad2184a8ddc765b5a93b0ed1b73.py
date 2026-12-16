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
# New Fusion Components
# -------------------------------------------------
class MultiHeadCrossAttention(nn.Module):
    """
    Lightweight cross-attention where Q comes from source (B1) and K/V from target (B3).
    Allows the fine-grained features from B1 to modulate the global context from B3.
    """
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        
        # Project to attention space
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        
        # Initializations for stability
        nn.init.zeros_(self.o_proj.weight) # Start as identity-ish (no change)

    def forward(self, q, k, v):
        B, N, D = q.shape
        # q: [B, N, D], k: [B, M, D], v: [B, M, D]
        M = k.shape[1]
        
        # Project
        q = self.q_proj(q).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(B, M, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(B, M, self.heads, self.head_dim).transpose(1, 2)
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        
        # Combine heads
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.o_proj(out)

class FusionHead(nn.Module):
    """
    Fuses global and local features using cross-attention and gating.
    """
    def __init__(self, dim_b3, dim_b1, dropout=0.1):
        super().__init__()
        # 1. Align dimensions
        self.proj_b3 = nn.Linear(dim_b3, dim_b1)
        
        # 2. Cross-Attention: B1 (query) attends to B3 (key/value)
        # We treat B3's global vector as a single token (M=1) or expand it?
        # Better: Treat B3's global vector as the context.
        # To make attention meaningful, we might want to use a small number of "query" tokens from B1.
        # However, B1 is flattened to a vector. 
        # Strategy: 
        # 1. Global B3 -> [B, D]
        # 2. Local B1 -> [B, D]
        # 3. Cross Attention: Q from B1, K/V from B3.
        # Since B3 is a single vector, Attention is just a weighted sum (essentially a linear layer with soft gating).
        # To make it more powerful, we can treat the B1 features as a sequence of 1 token? 
        # Actually, if B1 is flattened, it's just two vectors. 
        # Let's use a simpler, robust fusion: Gated Fusion + Residual.
        
        # Gating network
        self.gate = nn.Sequential(
            nn.Linear(dim_b1 + dim_b3, dim_b1),
            nn.GELU(),
            nn.Linear(dim_b1, dim_b1)
        )
        
        # Feature transformation
        self.transform = nn.Sequential(
            nn.Linear(dim_b1, dim_b1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_b1, dim_b1)
        )
        
        self.norm1 = nn.LayerNorm(dim_b1)
        self.norm2 = nn.LayerNorm(dim_b1)

    def forward(self, f_b3, f_b1):
        # f_b3: [B, D_b3], f_b1: [B, D_b1]
        f_b3_proj = self.proj_b3(f_b3) # [B, D_b1]
        
        # Concatenate for gate
        combined = torch.cat([f_b3_proj, f_b1], dim=1)
        g = torch.sigmoid(self.gate(combined)) # [B, D_b1]
        
        # Transform B1 features
        h = self.transform(f_b1)
        
        # Fuse: g * h + (1-g) * f_b3_proj ? Or g * h + f_b3_proj?
        # Let's do: fused = g * h + (1 - g) * f_b3_proj
        # This allows the network to switch between "trust B1 local" and "trust B3 global"
        fused = g * h + (1 - g) * f_b3_proj
        
        # Add residual connection from original B3 (projected) to ensure gradient flow
        # fused = fused + f_b3_proj * 0.1 ? No, let's keep it clean.
        # Apply normalization
        fused = self.norm1(fused)
        
        # Second stage: Combine again?
        # Let's just return fused.
        return fused

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones
        # B3: Keep spatial? No, global pool is strong. Let's get global vector.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=1).to(device)
        
        # B1: Keep spatial to get richer local features? 
        # The record resized B1 to 14x14 and processed it. 
        # If we truncate B1, we get a feature map. 
        # EfficientNet-B1 has 4 stages. 
        # Stage 0: 128x128, 32ch
        # Stage 1: 64x64, 16ch
        # Stage 2: 32x32, 72ch
        # Stage 3: 16x16, 120ch
        # Stage 4: 8x8, 208ch
        # Stage 5: 4x4, 344ch
        # Stage 6: 2x2, 512ch
        # Stage 7: 1x1, 1280ch
        # If we truncate=1, we get the 1280 channel vector (Global Avg Pool output before classifier? No, truncate=1 removes the last layer (classifier)).
        # Wait, TorchVision wrapper logic:
        # layers[:-1] if truncate=1.
        # EfficientNet model structure in torchvision:
        # features (nn.Sequential of blocks) -> avgpool -> dropout -> classifier
        # If we remove classifier, we get avgpool output? 
        # Let's check standard torchvision EfficientNet structure.
        # It usually ends with `classifier`. 
        # So truncate=1 gives us the output of the layer before classifier, which is often the global average pool or dropout.
        # Let's assume truncate=1 gives us the global feature vector.
        
        # To get "local" features from B1, we should truncate earlier.
        # Let's truncate B1 at stage 5 or 6 to get spatial maps.
        # EfficientNet-B1 has 8 stages in `features`.
        # If we want spatial maps, we need to keep the spatial dimensions.
        # Let's use truncate=2 for B1? 
        # If truncate=2, we remove the last 2 layers.
        # If the last layer is classifier, and the one before is avgpool... 
        # Removing avgpool gives us the feature map before pooling.
        # This is ideal for "local" features.
        
        # Let's verify: 
        # EfficientNet B1 features:
        # 0-7: Conv/MBConv blocks.
        # Then avgpool.
        # Then classifier.
        # So `layers` in wrapper: [features, avgpool, classifier]? 
        # Actually, torchvision models often have `self.features`, `self.avgpool`, `self.classifier`.
        # So `named_children` gives ['features', 'avgpool', 'classifier'].
        # truncate=1 -> removes 'classifier'. Output is avgpool (vector).
        # truncate=2 -> removes 'classifier', 'avgpool'. Output is 'features' (spatial map).
        
        # So:
        # B3: truncate=1 (Global Vector, 1280 dims)
        # B1: truncate=2 (Spatial Map, 512 channels, 2x2 spatial? No, B1 ends with 512 channels at 2x2? 
        # Let's check B1 channels: 
        # B1: 32, 16, 72, 120, 208, 344, 512, 1280.
        # The last conv block in features outputs 1280 channels? 
        # In EfficientNet, the last stage of `features` outputs the highest channel count (1280 for B1? No, B1 is 1280 at the end).
        # Wait, B1 width multiplier is 1.0. 
        # Base channels: 32, 16, 72, 120, 208, 344, 512, 1280.
        # So the output of `features` is 1280 channels, spatial size depends on input.
        # For 224 input, spatial is 7x7.
        # For 256 input, spatial is 8x8.
        
        # So B1 with truncate=2 gives [B, 1280, H, W].
        # B3 with truncate=1 gives [B, 1536] (B3 is 1.2x width? B3 is 1536 channels).
        
        # Strategy:
        # 1. Get B3 global vector (1536 dims).
        # 2. Get B1 spatial map (1280 channels, 8x8).
        # 3. Process B1 map to get a vector? Or use it directly in attention?
        # Since B3 is a vector, we can't do standard attention over spatial dims easily without expanding B3.
        # Let's flatten B1 to [B, 1280*64] -> too big.
        # Let's pool B1 to [B, 1280] using AdaptiveAvgPool? That's just another global pool.
        # The record used conv layers on B1.
        
        # New Idea: 
        # Use B1's spatial map to generate a set of "key/value" tokens for attention?
        # Or, simpler: 
        # 1. Pool B1 spatial map to a vector (e.g. AvgPool -> 1280 dims).
        # 2. Use Gated Fusion between B3 (1536) and B1 (1280).
        
        # Let's stick to the Gated Fusion idea but make it robust.
        # We will:
        # 1. B3 -> Global Vector (1536)
        # 2. B1 -> Spatial Map (1280, 8x8) -> AdaptiveAvgPool -> (1280)
        # 3. Fuse (1536, 1280) -> (2048) via Gated Fusion.
        
        # To make it "substantial", let's add a small transformer block on the fused vector?
        # Or, use the B1 spatial map to compute attention weights that modulate B3?
        
        # Let's try:
        # 1. B3 Global Vector (1536)
        # 2. B1 Spatial Map (1280, 8x8)
        # 3. Compute "local importance" from B1: AvgPool(B1) -> (1280).
        # 4. Project B1 local to 1536 dims.
        # 5. Gated Fusion.
        
        # This is similar to the record but with better fusion (Gating + LayerNorm).
        
        # Let's refine: 
        # Use B1's spatial map to create a "context" that modulates B3.
        # 1. B3: [B, 1536]
        # 2. B1: [B, 1280, 8, 8]
        # 3. Flatten B1? No.
        # 4. Let's use a small CNN on B1 to reduce channels to 256, then flatten to 256*64=16384? Too big.
        # 5. Let's just pool B1 to 1280.
        
        # Okay, I will implement a robust Gated Fusion with LayerNorm.
        
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        # Dimensions
        dim_b3 = 1536
        dim_b1 = 1280
        
        # Projection to align dims
        self.proj_b1 = nn.Linear(dim_b1, dim_b3)
        
        # Gated Fusion
        self.gate_net = nn.Sequential(
            nn.Linear(dim_b3 * 2, dim_b3),
            nn.GELU(),
            nn.Linear(dim_b3, dim_b3)
        )
        
        self.norm = nn.LayerNorm(dim_b3)
        
        # Classifier
        self.classifier = nn.Linear(dim_b3, out_shape[0])
        
        # Init
        self._init_params()
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _init_params(self):
        # Initialize gate to 0.5 (sigmoid(0)=0.5) for balanced start
        with torch.no_grad():
            # Last layer of gate_net is Linear(dim_b3, dim_b3)
            # We want output to be 0 before activation? 
            # If we want sigmoid(gate) to be 0.5, gate should be 0.
            # So init last layer weight to 0?
            # But we also have the first layer.
            # Let's just use default init, it's usually fine.
            pass

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
            
        # B3: Global Vector
        f_b3 = self.backbone_a(x)
        if f_b3.dim() == 4:
            f_b3 = adaptive_pool_flatten(f_b3)
        else:
            f_b3 = f_b3.flatten(1)
            
        # B1: Spatial Map -> Pool
        f_b1_map = self.backbone_b(x)
        if f_b1_map.dim() == 4:
            # [B, 1280, H, W]
            f_b1 = adaptive_pool_flatten(f_b1_map)
        else:
            f_b1 = f_b1_map.flatten(1)
            
        # Align dims
        f_b1_proj = self.proj_b1(f_b1) # [B, 1536]
        
        # Gating
        combined = torch.cat([f_b3, f_b1_proj], dim=1) # [B, 3072]
        gate = torch.sigmoid(self.gate_net(combined)) # [B, 1536]
        
        # Fuse
        # We want to fuse the two streams.
        # Option 1: g * f_b3 + (1-g) * f_b1_proj
        # Option 2: g * (f_b3 + f_b1_proj)
        # Let's use Option 1, it's a convex combination.
        fused = gate * f_b3 + (1 - gate) * f_b1_proj
        
        # Normalize
        fused = self.norm(fused)
        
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