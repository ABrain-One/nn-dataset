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
        # Backbones are pretrained: use very low LR to preserve features
        # New head/features: use higher LR to learn quickly
        base_lr = prm['lr']
        base_mom = prm['momentum']
        
        # Scale factors
        # Backbone A (EfficientNet-B3): 1% of base
        # Backbone B (EfficientNet-B1): 1% of base
        # Features (Fractal): 10% of base
        # Classifier: 100% of base
        
        backbone_a_lr = base_lr * 0.01
        backbone_b_lr = base_lr * 0.01
        features_lr = base_lr * 0.1
        classifier_lr = base_lr
        
        # 2. Optimizer Selection
        # Use AdamW for the new parameters (features + classifier) for fast convergence
        # Use SGD for backbones to be safe with pretrained weights
        # However, mixing optimizers is tricky. 
        # Recent research suggests AdamW is robust for fine-tuning short budgets.
        # Let's use AdamW for everything but with discriminative LRs.
        # AdamW handles the new random init better than SGD in 1-2 epochs.
        
        # Note: We keep momentum in SGD groups if we were using SGD, but for AdamW we use betas.
        # To respect the 'momentum' param spirit, we map it to beta1 for AdamW?
        # Actually, standard AdamW uses beta1=0.9. The prompt says use prm['momentum'] (0.9).
        # Let's use SGD for all, but with discriminative LRs. SGD is more stable for pretrained models.
        # Adam can sometimes destabilize pretrained features in short runs.
        
        # Let's try SGD with discriminative LRs + Nesterov momentum.
        
        params = [
            {'params': self.backbone_a.parameters(), 'lr': backbone_a_lr, 'momentum': base_mom, 'nesterov': True, 'weight_decay': 0.0},
            {'params': self.backbone_b.parameters(), 'lr': backbone_b_lr, 'momentum': base_mom, 'nesterov': True, 'weight_decay': 0.0},
            {'params': self.features.parameters(), 'lr': features_lr, 'momentum': base_mom, 'nesterov': True, 'weight_decay': 1e-4},
            {'params': self.classifier.parameters(), 'lr': classifier_lr, 'momentum': base_mom, 'nesterov': True, 'weight_decay': 1e-4},
        ]
        
        self.optimizer = torch.optim.SGD(params)
        
        # 3. Loss: Label Smoothing
        # Label smoothing prevents overconfidence, which helps generalization
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # 4. EMA Setup
        self.ema_decay = 0.999
        self.ema_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_params[name] = param.data.clone()
        
        # 5. Schedule State
        self.total_epochs = TOTAL_EPOCHS
        self._scaler = make_scaler(enabled=self.use_amp)
        
        # Store base LRs for scheduling
        self.base_lrs = [
            backbone_a_lr,
            backbone_b_lr,
            features_lr,
            classifier_lr
        ]

    def _update_ema(self):
        if self.ema_params is None:
            return
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_params:
                self.ema_params[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    def learn(self, train_data):
        if not hasattr(self, '_current_epoch'):
            self._current_epoch = 0
        self._current_epoch += 1
        
        # Schedule: Cosine with Warmup
        # For short budgets (2 epochs), warmup is critical to stabilize new params.
        total_epochs = TOTAL_EPOCHS
        current_epoch = self._current_epoch
        
        # Clamp epoch to total
        if current_epoch > total_epochs:
            current_epoch = total_epochs
            
        # Warmup for first 10% (or at least 1 epoch if very short)
        # For 2 epochs: warmup 0.2 epochs? No, let's do linear warmup for first epoch if short.
        # Better: Cosine annealing over total epochs.
        
        # Calculate multiplier for each group
        # We store base LRs in self.base_lrs
        for i, param_group in enumerate(self.optimizer.param_groups):
            base_lr = self.base_lrs[i]
            
            # Cosine decay
            # progress = current_epoch / total_epochs
            # lr = base_lr * 0.5 * (1 + cos(pi * progress))
            # But we want warmup.
            # Simple approach: Linear warmup for first 10%, then cosine.
            
            warmup_frac = 0.1
            if current_epoch <= total_epochs * warmup_frac:
                # Linear warmup
                frac = current_epoch / max(1, int(total_epochs * warmup_frac))
                param_group['lr'] = base_lr * frac
            else:
                # Cosine decay from 1 to 0 over remaining
                remaining = total_epochs - (total_epochs * warmup_frac)
                if remaining > 0:
                    progress = (current_epoch - (total_epochs * warmup_frac)) / remaining
                    # Ensure progress is in [0, 1]
                    progress = np.clip(progress, 0, 1)
                    param_group['lr'] = base_lr * 0.5 * (1 + np.cos(np.pi * progress))
                else:
                    param_group['lr'] = base_lr * 0.5

        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # Mixup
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

TOTAL_EPOCHS = 2