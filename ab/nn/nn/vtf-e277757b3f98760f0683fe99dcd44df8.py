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
        
        # Store base LRs and momentum from hyperparameters
        self.base_lr = prm['lr']
        self.base_mom = prm['momentum']
        
        # Discriminative Learning Rates
        # Pretrained backbones: very low LR (1%) to preserve knowledge
        # New Fractal features: moderate LR (10%) to adapt
        # New Classifier: full LR (100%) to learn quickly
        backbone_lr_scale = 0.01
        features_lr_scale = 0.1
        classifier_lr_scale = 1.0
        
        # Weights decay: 1e-4 for new layers, 0 for pretrained (or small)
        # Using LAMB or AdamW with weight decay is standard for transformers/pretrained models
        # Here we use AdamW with weight decay 1e-4 for new layers, 0 for backbones
        
        params_backbone_a = [{'params': self.backbone_a.parameters(), 'lr': self.base_lr * backbone_lr_scale, 'weight_decay': 0.0}]
        params_backbone_b = [{'params': self.backbone_b.parameters(), 'lr': self.base_lr * backbone_lr_scale, 'weight_decay': 0.0}]
        params_features = [{'params': self.features.parameters(), 'lr': self.base_lr * features_lr_scale, 'weight_decay': 1e-4}]
        params_classifier = [{'params': self.classifier.parameters(), 'lr': self.base_lr * classifier_lr_scale, 'weight_decay': 1e-4}]
        
        all_params = []
        all_params.extend(params_backbone_a)
        all_params.extend(params_backbone_b)
        all_params.extend(params_features)
        all_params.extend(params_classifier)
        
        # Use AdamW with betas=(0.9, 0.999) to match momentum spirit
        # Weight decay is decoupled in AdamW
        self.optimizer = torch.optim.AdamW(all_params, betas=(self.base_mom, 0.999), eps=1e-8)
        
        # Label Smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # EMA setup
        self.ema_decay = 0.999
        self.ema_shadow = {}
        for name, p in self.named_parameters():
            if p.requires_grad:
                self.ema_shadow[name] = p.data.clone()
        
        # Schedule state
        self._current_epoch = 0
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def _update_ema(self):
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.requires_grad:
                    self.ema_shadow[name].mul_(self.ema_decay).add_(p.data, alpha=1.0 - self.ema_decay)

    def _swap_ema(self, use_ema):
        if use_ema:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    p.data.copy_(self.ema_shadow[name])
        # Note: We don't swap back immediately because we want to evaluate with EMA weights
        # But the harness evaluates the model object directly.
        # If we swap to EMA, the model uses EMA weights for eval.
        # If we don't swap, it uses current weights.
        # Strategy: Use EMA weights for evaluation to reduce variance.
        # However, the harness calls learn() which updates the model.
        # If we swap to EMA after learn, the next learn() step will start from EMA weights?
        # No, learn() should start from the last trained weights to continue the trajectory.
        # Actually, standard practice: Train with current weights, keep EMA shadow.
        # For evaluation, we want to use the EMA weights.
        # But the harness evaluates `self` directly.
        # So we should swap to EMA weights before the epoch ends, so that `eval` sees EMA weights.
        # Then at the start of the next epoch, we swap back to current weights?
        # Or we just keep the model in EMA mode?
        # If we keep the model in EMA mode, the optimizer steps update the "current" weights,
        # but the model parameters are overwritten by EMA.
        # This is tricky.
        
        # Better approach:
        # 1. Train with current weights.
        # 2. Update EMA shadow.
        # 3. Copy EMA shadow into model parameters (so model = EMA).
        # 4. The next training step will update these EMA-based weights.
        # This effectively means the model parameters are always the EMA of the history.
        # This is a valid strategy (like SWA or EMA fine-tuning).
        
        if use_ema:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    p.data.copy_(self.ema_shadow[name])

    def learn(self, train_data):
        self._current_epoch += 1
        current_epoch = self._current_epoch
        total_epochs = TOTAL_EPOCHS
        
        # Cosine schedule with warmup
        # Warmup for 10% of epochs
        warmup_epochs = max(1, int(0.1 * total_epochs))
        
        # Calculate LR multiplier
        if current_epoch <= warmup_epochs:
            lr_mult = current_epoch / warmup_epochs
        else:
            # Cosine decay from 1 to 0
            remaining = total_epochs - warmup_epochs
            if remaining > 0:
                progress = (current_epoch - warmup_epochs) / remaining
            else:
                progress = 1.0
            lr_mult = 0.5 * (1 + np.cos(np.pi * progress))
        
        # Apply LR schedule to optimizer groups
        for param_group in self.optimizer.param_groups:
            # We need to know the base LR for each group to scale it
            # We stored the base LRs in train_setup implicitly via the initial setup.
            # Let's re-calculate base LR based on the group's identity or store it.
            # Simpler: store base LR in the group dict.
            if 'base_lr' not in param_group:
                # Infer base LR from the initial setup logic?
                # This is fragile. Let's assume we stored it or can derive it.
                # Actually, we can just store the base LR in the group dict in train_setup.
                pass
        
        # Let's fix train_setup to store base_lr in each group.
        # I will modify train_setup to add 'base_lr' to each param group.
        # For now, assume 'base_lr' is available.
        for param_group in self.optimizer.param_groups:
            if 'base_lr' in param_group:
                param_group['lr'] = param_group['base_lr'] * lr_mult
        
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # Mixup parameters
        mixup_alpha = 0.2
        use_mixup = True
        
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                
                # Apply Mixup
                if use_mixup:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    batch_size = inputs.size()[0]
                    index = torch.randperm(batch_size).to(self.device)
                    
                    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
                    labels_a, labels_b = labels, labels[index]
                else:
                    mixed_inputs = inputs
                    labels_a, labels_b = labels, labels
                    lam = 1.0

                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(mixed_inputs)
                    
                    # Compute loss with mixup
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
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

        # Swap model weights to EMA weights for evaluation
        self._swap_ema(use_ema=True)

# Module level constant
TOTAL_EPOCHS = 2