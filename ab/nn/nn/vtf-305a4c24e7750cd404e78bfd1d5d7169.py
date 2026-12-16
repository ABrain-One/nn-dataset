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
        
        # 1. Discriminative Learning Rates
        base_lr = prm['lr']       # 0.01
        base_mom = prm['momentum'] # 0.9
        
        # Backbones: Very low LR
        lr_backbone = base_lr * 0.01  # 0.0001
        # New Features: Medium LR
        lr_features = base_lr * 0.1   # 0.001
        # Classifier Head: High LR
        lr_head = base_lr             # 0.01
        
        wd = 1e-4 
        
        param_groups = [
            {
                'params': self.backbone_a.parameters(),
                'lr': lr_backbone,
                'betas': (base_mom, 0.999),
                'weight_decay': wd
            },
            {
                'params': self.backbone_b.parameters(),
                'lr': lr_backbone,
                'betas': (base_mom, 0.999),
                'weight_decay': wd
            },
            {
                'params': self.features.parameters(),
                'lr': lr_features,
                'betas': (base_mom, 0.999),
                'weight_decay': wd
            },
            {
                'params': self.classifier.parameters(),
                'lr': lr_head,
                'betas': (base_mom, 0.999),
                'weight_decay': wd
            }
        ]
        
        self.optimizer = torch.optim.AdamW(param_groups)
        
        # Store base LRs for scheduling
        self.base_lrs = [g['lr'] for g in param_groups]
        
        # 2. Label Smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # 3. Schedule State
        self.total_epochs = TOTAL_EPOCHS
        self.current_step = 0
        # Estimate batches per epoch. CIFAR-10 train: 50k images, batch 32 -> ~1563 batches.
        # We use this to define total_steps for the cosine schedule.
        self.estimated_batches_per_epoch = 1563 
        self.total_steps = self.total_epochs * self.estimated_batches_per_epoch
        
        # 4. EMA
        self.ema_decay = 0.999
        self.ema_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_params[name] = param.data.clone()
        
        self._scaler = make_scaler(enabled=self.use_amp)
        
        # 5. CutMix/Mixup Config
        self.use_cutmix = True
        self.mixup_alpha = 0.2
        self.cutmix_alpha = 1.0

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_params is None:
            return
        for name, param in self.named_parameters():
            if param.requires_grad:
                if name in self.ema_params:
                    self.ema_params[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    def _apply_ema_weights(self):
        # Swap in EMA weights for evaluation
        if self.ema_params is None:
            return
        self._backup_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_params:
                self._backup_params[name] = param.data.clone()
                param.data.copy_(self.ema_params[name])

    def _restore_ema_weights(self):
        # Restore original weights
        if not hasattr(self, '_backup_params') or self._backup_params is None:
            return
        for name, param in self.named_parameters():
            if name in self._backup_params:
                param.data.copy_(self._backup_params[name])
        self._backup_params = None

    def _get_lr_scale(self):
        # Cosine schedule with warmup
        # For short runs, fast ramp up/down.
        total_epochs = self.total_epochs
        current_epoch_float = self.current_step / self.estimated_batches_per_epoch if self.estimated_batches_per_epoch else 0
        
        # Warmup for first 10% of training
        warmup_epochs = max(0.1 * total_epochs, 0.1)
        
        if current_epoch_float < warmup_epochs:
            return current_epoch_float / warmup_epochs
        else:
            progress = (current_epoch_float - warmup_epochs) / (total_epochs - warmup_epochs)
            if progress >= 1.0:
                return 0.0
            return 0.5 * (1 + np.cos(np.pi * progress))

    def learn(self, train_data):
        # Restore raw weights at start of training
        self._restore_ema_weights()
        
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                
                # Update Step and LR Schedule
                self.current_step += 1
                lr_scale = self._get_lr_scale()
                
                # Apply LR scale to all groups
                for i, param_group in enumerate(self.optimizer.param_groups):
                    param_group['lr'] = self.base_lrs[i] * lr_scale

                # --- CutMix / Mixup ---
                # Use CutMix 50% of the time, Mixup 50% of the time
                # CutMix is generally superior for fine-tuning
                if self.use_cutmix and np.random.rand() < 0.5:
                    # CutMix
                    lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
                    B, C, H, W = inputs.shape
                    rand_index = torch.randperm(B).to(self.device)
                    
                    # Generate random box
                    cut_ratio = np.sqrt(1.0 - lam)
                    cut_w = int(W * cut_ratio)
                    cut_h = int(H * cut_ratio)
                    cx = np.random.randint(W)
                    cy = np.random.randint(H)
                    
                    bbx1 = np.clip(cx - cut_w // 2, 0, W)
                    bby1 = np.clip(cy - cut_h // 2, 0, H)
                    bbx2 = np.clip(cx + cut_w // 2, 0, W)
                    bby2 = np.clip(cy + cut_h // 2, 0, H)
                    
                    inputs[:, :, bbx1:bbx2, bby1:bby2] = inputs[rand_index, :, bbx1:bbx2, bby1:bby2]
                    
                    # Adjust lambda for area
                    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
                    
                    labels_a = labels
                    labels_b = labels[rand_index]
                    mixed_inputs = inputs
                else:
                    # Mixup
                    lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
                    B = inputs.size(0)
                    rand_index = torch.randperm(B).to(self.device)
                    mixed_inputs = lam * inputs + (1 - lam) * inputs[rand_index]
                    labels_a = labels
                    labels_b = labels[rand_index]

                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(mixed_inputs)
                    
                    # Loss with Mixup/CutMix
                    loss_a = self.criterion(outputs, labels_a)
                    loss_b = self.criterion(outputs, labels_b)
                    loss = lam * loss_a + (1 - lam) * loss_b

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
                    
                # Update EMA
                self._update_ema()

        finally:
            # Apply EMA weights before the implicit evaluation at the end of the epoch
            self._apply_ema_weights()
            
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

# Module level constant
TOTAL_EPOCHS = 10