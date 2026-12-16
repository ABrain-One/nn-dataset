import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler

TOTAL_EPOCHS = 2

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
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        self.features = nn.Sequential()
        curr_ch = 1280
        channels = [64 * (2 ** i) for i in range(2)]
        for i, out_ch in enumerate(channels):
            self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, dropout_prob))
            curr_ch = out_ch

        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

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
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        x_bf = self.backbone_b(x)
        if x_bf.dim() == 2:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
            
        f_bf = adaptive_pool_flatten(self.features(x_bf))
        fused = torch.cat([f_a, f_bf], dim=1)
        if is_probing: return fused
        return self.classifier(fused)
    
    def train_setup(self, prm):
        self.to(self.device)
        # 1. Label Smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        # 2. Discriminative Learning Rates (LLRD)
        # Pretrained backbones need lower LR to avoid catastrophic forgetting.
        # New head/features need higher LR to adapt quickly.
        base_lr = float(prm['lr'])
        base_mom = float(prm['momentum'])
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.features.parameters()) + list(self.classifier.parameters())
        
        # Scale down backbones significantly (0.1x) to preserve pretrained features
        # Scale up head (1.0x base, but base is 0.01, so maybe 0.05 is good for head? 
        # Actually, standard practice: Backbone 1e-4, Head 1e-2 or 1e-3.
        # Given base 0.01, let's use 0.001 for backbones and 0.01 for head.
        # Or even more aggressive: Backbone 0.0005, Head 0.01.
        
        param_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.1, 'momentum': base_mom},
            {'params': head_params, 'lr': base_lr, 'momentum': base_mom}
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=base_mom,
            weight_decay=0.0
        )
        
        # 3. EMA Setup
        self.ema_decay = 0.999
        self.ema_shadow = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name] = param.data.clone()
        
        # 4. State for Scheduling
        self._scaler = make_scaler(enabled=self.use_amp)
        self.epoch_count = 0

    def _update_ema(self):
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_shadow:
                self.ema_shadow[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    def _load_ema(self):
        # Store current weights, load EMA weights
        self._saved_weights = {}
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_shadow:
                self._saved_weights[name] = param.data.clone()
                param.data.copy_(self.ema_shadow[name])

    def _restore_weights(self):
        for name, param in self.named_parameters():
            if param.requires_grad and name in self._saved_weights:
                param.data.copy_(self._saved_weights[name])
        self._saved_weights = {}

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        self.epoch_count += 1
        
        # Cosine Annealing with Warmup
        # Warmup for 10% of total epochs (or at least 1 epoch if short)
        total_epochs = TOTAL_EPOCHS
        warmup_epochs = max(1, int(0.1 * total_epochs))
        
        # Determine current epoch index (0-indexed for scheduler)
        current_epoch = self.epoch_count - 1
        
        if current_epoch < warmup_epochs:
            # Linear warmup
            lr_scale = (current_epoch + 1) / warmup_epochs
        else:
            # Cosine decay
            progress = (current_epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            lr_scale = 0.5 * (1.0 + np.cos(np.pi * progress))
        
        # Apply LR scaling to param groups
        # We need to store the base LRs to scale them correctly
        if not hasattr(self, 'base_lrs'):
            self.base_lrs = [g['lr'] for g in self.optimizer.param_groups]
            
        for i, group in enumerate(self.optimizer.param_groups):
            group['lr'] = self.base_lrs[i] * lr_scale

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
                
                self._update_ema()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()
            
            # Evaluation uses the model in eval mode. 
            # We swap in EMA weights for evaluation to improve stability/accuracy.
            self._load_ema()