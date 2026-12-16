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
# SwiGLU Fusion Module
# -------------------------------------------------
class SwiGLUFusion(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        # SwiGLU: SiLU(W1 x) * (W2 x)
        # We project the fused input to a larger hidden space, split into two, apply SiLU to one, multiply, then project back.
        self.fc_gate = nn.Linear(input_dim, hidden_dim)
        self.fc_value = nn.Linear(input_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (B, input_dim)
        gate = self.fc_gate(x)
        value = self.fc_value(x)
        # Apply SiLU to the gate
        gate = nn.SiLU()(gate)
        # Element-wise multiplication
        h = gate * value
        # Project to output dim
        return self.fc_out(h)

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_SwiGLU_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3 and B1
        # We use truncate=1 to get the spatial feature maps
        # B3: 1536 channels
        # B1: 1280 channels
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # We will pool both to get global vectors
        # B3: 1536
        # B1: 1280
        dim_a = 1536
        dim_b = 1280
        
        # SwiGLU Fusion Module
        # Input: Concatenated [A, B] -> 2816
        self.fuse_dim = dim_a + dim_b
        
        # Output dim: Keep it similar to input for the classifier, or slightly reduced?
        # Let's project to a hidden dim, then back to fuse_dim or a bit less.
        # To save params and potentially regularize, let's project to 2048 or keep 2816?
        # The record used Linear(2816, 10).
        # Let's try SwiGLU with hidden_dim = 2 * fuse_dim / 3? Or just fuse_dim?
        # SwiGLU usually expands. Let's use hidden_dim = fuse_dim for simplicity and capacity.
        # Params: 2 * 2816 * 2816 + 2816 * 2816 ~ 24M. Too many.
        # Let's reduce hidden_dim to 1024.
        # Params: 2 * 2816 * 1024 + 1024 * 2816 ~ 8.6M.
        # Total params: ~12M (backbones) + 8.6M (fusion) + 0.03M (classifier) < 30M.
        
        hidden_dim = 1024
        output_dim = 2816 # Keep dimensionality high for the linear layer
        
        self.fusion = SwiGLUFusion(self.fuse_dim, output_dim, hidden_dim)
        
        # Initialize parameters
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
        # Initialize SwiGLU layers
        nn.init.kaiming_uniform_(self.fusion.fc_gate.weight, a=np.sqrt(5))
        nn.init.zeros_(self.fusion.fc_gate.bias)
        nn.init.kaiming_uniform_(self.fusion.fc_value.weight, a=np.sqrt(5))
        nn.init.zeros_(self.fusion.fc_value.bias)
        nn.init.kaiming_uniform_(self.fusion.fc_out.weight, a=np.sqrt(5))
        nn.init.zeros_(self.fusion.fc_out.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Take pooled outputs from both backbones
        f_a = adaptive_pool_flatten(self.backbone_a(x)) # 1536
        f_b = adaptive_pool_flatten(self.backbone_b(x)) # 1280
        
        # Concat
        fused_input = torch.cat([f_a, f_b], dim=1) # 2816
        
        # SwiGLU Fusion
        fused = self.fusion(fused_input)
        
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