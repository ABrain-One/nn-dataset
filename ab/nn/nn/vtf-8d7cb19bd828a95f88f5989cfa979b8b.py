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
        # EfficientNet-B3: Output spatial map is 1536x7x7
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        
        # EfficientNet-B1: Output spatial map is 1280x14x14
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)

        # Fusion Head:
        # 1. Project both to a common dimension (e.g., 256)
        # 2. Reshape to sequences of length H*W (49 for A, 196 for B)
        # 3. Cross-Attention: A attends to B (Global Context from A queries Local Details from B)
        # 4. Global Pool the result
        
        proj_dim = 256
        
        # Projections to common dim
        # EfficientNet-B3 feature map has 1536 channels
        self.proj_a = nn.Conv2d(1536, proj_dim, kernel_size=1)
        # EfficientNet-B1 feature map has 1280 channels
        self.proj_b = nn.Conv2d(1280, proj_dim, kernel_size=1)
        
        # Cross Attention Module
        # Q from A (49 tokens), K,V from B (196 tokens)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=8,
            dropout=0.0,
            batch_first=True
        )
        
        # Self Attention on the fused result (to mix spatial info)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=8,
            dropout=0.0,
            batch_first=True
        )
        
        # Normalizations
        self.norm1 = nn.LayerNorm(proj_dim)
        self.norm2 = nn.LayerNorm(proj_dim)
        
        # Final Projection to Classifier Input
        # We will pool the attended features to get a vector of size proj_dim
        # But wait, we also want to keep the original global info?
        # Let's fuse: [Global A, Global B, Attended Pooled]
        # Global A: 1536
        # Global B: 1280
        # Attended Pooled: proj_dim (256)
        # Total: 3072
        
        self.classifier_proj = nn.Identity() # Placeholder, classifier is built in infer
        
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
        # Initialize attention weights
        for m in self.modules():
            if isinstance(m, nn.MultiheadAttention):
                # Default init is usually fine, but let's ensure small weights for stability
                pass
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
        
        # 1. Extract Features
        # A: 1536 x 7 x 7
        feat_a = self.backbone_a(x) 
        # B: 1280 x 14 x 14
        feat_b = self.backbone_b(x)

        # 2. Global Pool Originals (for residual/fusion)
        g_a = adaptive_pool_flatten(feat_a) # (B, 1536)
        g_b = adaptive_pool_flatten(feat_b) # (B, 1280)

        # 3. Project to Common Dim
        p_a = self.proj_a(feat_a) # (B, 256, 7, 7)
        p_b = self.proj_b(feat_b) # (B, 256, 14, 14)
        
        # 4. Reshape to Sequence (B, L, D)
        B, C, H_a, W_a = p_a.shape
        H_b, W_b = p_b.shape[2], p_b.shape[3]
        
        seq_a = p_a.flatten(2).transpose(1, 2) # (B, 49, 256)
        seq_b = p_b.flatten(2).transpose(1, 2) # (B, 196, 256)
        
        # 5. Cross Attention: Query from A, Key/Value from B
        # This allows A's global context to select relevant local patches from B
        attn_out_a, _ = self.cross_attn(query=seq_a, key=seq_b, value=seq_b)
        
        # 6. Add & Norm
        seq_a_fused = self.norm1(seq_a + attn_out_a)
        
        # 7. Self Attention on the fused A-sequence to mix spatial info
        self_out, _ = self.self_attn(seq_a_fused, seq_a_fused, seq_a_fused)
        seq_a_final = self.norm2(seq_a_fused + self_out)
        
        # 8. Pool the final sequence to get a vector
        g_fused = seq_a_final.mean(dim=1) # (B, 256)
        
        # 9. Concatenate
        fused = torch.cat([g_a, g_b, g_fused], dim=1)
        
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