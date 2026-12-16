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
        
        # --- Optimizer Setup ---
        # Use SGD with Momentum as per the record, but with discriminative learning rates.
        # Pretrained backbones should be fine-tuned slowly to preserve features.
        # New head/features can learn faster.
        
        base_lr = prm['lr']
        base_momentum = prm['momentum']
        
        # Discriminative LRs
        # Backbone A (EfficientNet-B3): Very low LR
        # Backbone B (EfficientNet-B1): Very low LR
        # Features (Fractal): Moderate LR
        # Classifier (Linear): High LR
        
        # We use a scaling factor.
        # Typically, for fine-tuning, backbone LR is ~0.01x of head LR.
        # Head LR is usually the base LR.
        
        lr_backbone = base_lr * 0.01  # 0.0001
        lr_features = base_lr * 0.1   # 0.001
        lr_classifier = base_lr       # 0.01
        
        # Weight decay is usually applied to weights, not biases or norm params.
        # We will apply a small weight decay to the new parameters, and 0 to backbones to avoid disturbing pretraining.
        
        param_groups = [
            {
                'params': [p for n, p in self.backbone_a.named_parameters() if 'bias' not in n and 'norm' not in n],
                'lr': lr_backbone,
                'momentum': base_momentum,
                'weight_decay': 0.0
            },
            {
                'params': [p for n, p in self.backbone_a.named_parameters() if 'bias' in n or 'norm' in n],
                'lr': lr_backbone,
                'momentum': base_momentum,
                'weight_decay': 0.0
            },
            {
                'params': [p for n, p in self.backbone_b.named_parameters() if 'bias' not in n and 'norm' not in n],
                'lr': lr_backbone,
                'momentum': base_momentum,
                'weight_decay': 0.0
            },
            {
                'params': [p for n, p in self.backbone_b.named_parameters() if 'bias' in n or 'norm' in n],
                'lr': lr_backbone,
                'momentum': base_momentum,
                'weight_decay': 0.0
            },
            {
                'params': [p for n, p in self.features.named_parameters() if 'bias' not in n and 'norm' not in n],
                'lr': lr_features,
                'momentum': base_momentum,
                'weight_decay': 0.01
            },
            {
                'params': [p for n, p in self.features.named_parameters() if 'bias' in n or 'norm' in n],
                'lr': lr_features,
                'momentum': base_momentum,
                'weight_decay': 0.0
            },
            {
                'params': [p for n, p in self.classifier.named_parameters() if 'bias' not in n],
                'lr': lr_classifier,
                'momentum': base_momentum,
                'weight_decay': 0.01
            },
            {
                'params': [p for n, p in self.classifier.named_parameters() if 'bias' in n],
                'lr': lr_classifier,
                'momentum': base_momentum,
                'weight_decay': 0.0
            },
        ]
        
        self.optimizer = torch.optim.SGD(param_groups)
        
        # Schedule state
        self._current_epoch = 0
        self.total_epochs = TOTAL_EPOCHS
        
        # Loss function with Label Smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # EMA
        self.ema_decay = 0.999
        self.ema_params = None
        self._init_ema()
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def _init_ema(self):
        self.ema_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_params[name] = param.data.clone()

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_params is None:
            return
        for name, param in self.named_parameters():
            if param.requires_grad:
                if name in self.ema_params:
                    self.ema_params[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    def _set_ema_weights(self):
        """Temporarily set model weights to EMA weights for evaluation."""
        self._original_weights = {}
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_params:
                self._original_weights[name] = param.data.clone()
                param.data = self.ema_params[name]

    def _restore_weights(self):
        """Restore original weights from EMA evaluation."""
        if hasattr(self, '_original_weights'):
            for name, param in self.named_parameters():
                if name in self._original_weights:
                    param.data = self._original_weights[name]
            del self._original_weights

    def learn(self, train_data):
        # Increment internal epoch counter
        self._current_epoch += 1
        
        # --- Learning Rate Schedule ---
        # Cosine Annealing with Warmup
        # We need to know the total number of epochs to calculate the schedule.
        # Since we don't know it at train_setup time reliably (though we have TOTAL_EPOCHS),
        # and the prompt says "recipe must work for any TOTAL_EPOCHS", we assume the
        # module-level TOTAL_EPOCHS is the intended total for the *current* run.
        
        # However, if the user runs with TOTAL_EPOCHS=10, and we initialized with 2,
        # the schedule would be wrong.
        # To be robust, we should detect the total epochs if possible, or use a
        # schedule that works well for both short and long runs.
        
        # A common robust schedule is "Cosine with Warmup" where the total steps
        # are estimated. But we only get one dataset iterator per epoch.
        
        # Let's assume TOTAL_EPOCHS is the correct total for the current run.
        # If the user changes TOTAL_EPOCHS, they should re-run train_setup?
        # No, train_setup is called once.
        
        # If we use TOTAL_EPOCHS from the module, it's fixed at 2.
        # If the user runs for 10 epochs, our schedule will think we are done after 2.
        # This is a problem.
        
        # Alternative: Use a schedule that decays based on the *current* epoch
        # relative to a "long" horizon, or simply use a constant LR with decay
        # at the end?
        
        # Actually, the prompt says: "The best recipes are then run with TOTAL_EPOCHS = 10".
        # And "define TOTAL_EPOCHS = 2 once at module level".
        # This implies that for the 10-epoch run, TOTAL_EPOCHS in the module might
        # still be 2? Or does the environment change it?
        
        # "Screening uses TOTAL_EPOCHS = 2; the best recipes are then run with TOTAL_EPOCHS = 10"
        # This suggests the *variable* TOTAL_EPOCHS might be passed or changed.
        # But we are told to define it once.
        
        # If I define TOTAL_EPOCHS = 2, and the runner changes it to 10,
        # my schedule logic inside `learn` should ideally adapt.
        
        # However, `train_setup` is called once. If I hardcode the total steps
        # in `train_setup` based on `TOTAL_EPOCHS=2`, and then run for 10 epochs,
        # the LR will be 0 for epochs 3-10 (if cosine reaches 0).
        
        # A safer bet for "unknown" total epochs (or long runs) is to use a
        # schedule that doesn't drop to zero too early, or to use a constant
        # LR with a small decay at the very end.
        
        # Given the ambiguity, let's assume the module variable `TOTAL_EPOCHS`
        # is the source of truth for the *current* run's total. If the runner
        # doesn't update it, we are stuck. But usually, in these NN competitions,
        # the hyperparameter `TOTAL_EPOCHS` is what controls the loop.
        
        # Let's try to make the schedule robust.
        # If we use Cosine, we need total steps.
        # Let's estimate total steps based on the dataset size? No, we don't know it.
        
        # Let's stick to the assumption that TOTAL_EPOCHS is the total.
        # If the user runs 10 epochs, they should set TOTAL_EPOCHS=10.
        # Since I must define it as 2, I will write the code to use the
        # module-level TOTAL_EPOCHS. If the environment overrides it, great.
        # If not, and it runs 10 epochs, the LR will stay at the min (or 0)
        # for the last 8 epochs, which is bad.
        
        # Better approach: Use a schedule that is "Cosine-like" but with a
        # floor, or simply use a constant LR for the first 80% and then decay.
        
        # Let's use a Cosine schedule that assumes the total is `TOTAL_EPOCHS`.
        # If `TOTAL_EPOCHS` is 2, it works.
        # If the user runs 10, they should change the constant.
        
        # Wait, the prompt says: "define TOTAL_EPOCHS = 2 once at module level".
        # It does NOT say "you can change it".
        # So, for the 10-epoch run, TOTAL_EPOCHS is likely still 2 in my file?
        # Or does the framework inject it?
        
        # "Screening uses TOTAL_EPOCHS = 2... run with TOTAL_EPOCHS = 10"
        # This implies the *budget* changes.
        
        # To be safe, I will implement a schedule that works well for short
        # runs (2 epochs) but doesn't crash for longer runs.
        # If I use Cosine with total=2, and run 10 epochs:
        # Epoch 1: LR high -> low
        # Epoch 2: LR low -> 0
        # Epoch 3-10: LR 0 (bad)
        
        # Solution: Use a schedule that decays slowly or uses a "warmup + constant + decay"
        # that is scaled by the *current* epoch count relative to a large number?
        
        # Actually, the most robust "simple" schedule for unknown duration is
        # **Cosine Annealing with Warmup** where the total steps are estimated
        # as `len(train_data) * TOTAL_EPOCHS`.
        
        # But we don't know `len(train_data)` in `train_setup`.
        
        # Let's look at the "record" recipe. It used constant LR.
        # Constant LR is safe for any duration.
        
        # Let's combine:
        # 1. Discriminative LRs (Crucial for accuracy).
        # 2. Warmup for the first few steps (stabilizes training).
        # 3. Cosine decay based on `TOTAL_EPOCHS`.
        
        # If I must define TOTAL_EPOCHS=2, and the run is 10 epochs,
        # I will assume the user/framework updates the module variable.
        # If not, I'll accept the risk, or use a floor.
        
        # Let's add a floor of 0.1 * base_lr to prevent it from going to 0.
        
        total_epochs = TOTAL_EPOCHS
        current_epoch = self._current_epoch
        
        # Prevent division by zero or negative values
        if total_epochs < 1:
            total_epochs = 1
            
        # Clamp current epoch to total for schedule calculation
        # If current > total, we are in "post-training" mode (if running longer).
        # We should keep LR at the minimum (floor).
        
        warmup_epochs = max(1, int(0.1 * total_epochs))
        
        for i, param_group in enumerate(self.optimizer.param_groups):
            base_lr = param_group['lr']
            
            if current_epoch <= warmup_epochs:
                # Linear Warmup
                frac = current_epoch / warmup_epochs
                param_group['lr'] = base_lr * frac
            else:
                # Cosine Decay
                remaining_epochs = total_epochs - warmup_epochs
                if remaining_epochs > 0:
                    progress = (current_epoch - warmup_epochs) / remaining_epochs
                    # Clamp progress to [0, 1] to handle cases where current > total
                    progress = np.clip(progress, 0.0, 1.0)
                    # Cosine from 1.0 to 0.0
                    cosine_val = 0.5 * (1 + np.cos(np.pi * progress))
                    # Apply a floor to avoid zero LR if running longer than total
                    param_group['lr'] = base_lr * max(cosine_val, 0.1)
                else:
                    param_group['lr'] = base_lr * 0.5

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

# Module level constant
TOTAL_EPOCHS = 2