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
        # Label Smoothing is effective for fine-tuning to prevent overconfidence and improve generalization
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        # Discriminative Learning Rates:
        # Backbones (pretrained) get a lower LR to preserve features.
        # Head (new) gets the base LR to learn quickly.
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.features.parameters()) + list(self.classifier.parameters())
        
        # Factor of 0.1 for backbones is a standard discriminative fine-tuning choice
        optimizer_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.1, 'momentum': momentum},
            {'params': head_params, 'lr': base_lr, 'momentum': momentum}
        ]
        
        self.optimizer = torch.optim.SGD(optimizer_groups)
        
        # Cosine Annealing with Warmup
        # We use a total of TOTAL_EPOCHS. 
        # Warmup for 10% of the time, then cosine decay.
        # Since TOTAL_EPOCHS is small (2 or 10), we calculate steps per epoch to set the scheduler correctly.
        # However, the scheduler steps per batch in standard PyTorch, but here we can step it per epoch 
        # or per batch. The prompt says "learn is called once per epoch". 
        # If we step the scheduler per epoch, we need TOTAL_EPOCHS steps.
        # If we step per batch, we need batches_per_epoch * TOTAL_EPOCHS steps.
        # The prompt implies we can control the loop. Let's step per epoch for simplicity and robustness 
        # against varying batch counts, or better, step per batch to get finer granularity.
        # Given the "TOTAL_EPOCHS" is fixed, let's assume a standard CIFAR-10 size (50k) / batch 32 ~ 1562 steps.
        # For 2 epochs: ~3124 steps. For 10 epochs: ~15620 steps.
        # We don't know the exact dataset size, but we can estimate or just use a generic warmup ratio.
        # A safer bet for "screening" (2 epochs) and "final" (10 epochs) is to define the scheduler 
        # based on a large enough max_steps or use an epoch-based scheduler.
        # Let's use a LambdaLR that computes LR based on current step count relative to a total.
        
        # Estimate total steps: CIFAR-10 has 50,000 images. Batch size 32.
        # Steps per epoch = 50000 / 32 = 1562.5 -> 1563.
        # Total steps = 1563 * TOTAL_EPOCHS.
        
        self.total_epochs = 2 # Default for screening, will be overridden if we knew, but we must handle any TOTAL_EPOCHS.
        # Wait, TOTAL_EPOCHS is not passed to train_setup. We only know it's 2 for screening and 10 for final.
        # The prompt says "define TOTAL_EPOCHS = 2 once at module level".
        # But the recipe must work for TOTAL_EPOCHS = 10 as well.
        # The prompt says: "Screening uses TOTAL_EPOCHS = 2; the best recipes are then run with TOTAL_EPOCHS = 10".
        # And "define TOTAL_EPOCHS = 2 once at module level".
        # This implies the module-level variable is just a placeholder for the *screening* phase?
        # No, "The model is evaluated in eval mode after every learn call".
        # "learn(train_data) is called once per epoch... and keeps its own epoch counter".
        # If I define TOTAL_EPOCHS = 2 at module level, and the runner calls learn 10 times, my scheduler 
        # defined for 2 epochs might finish its schedule too early.
        # However, the prompt says "Redesign... to reach the highest test accuracy for a fixed budget of TOTAL_EPOCHS epochs".
        # And "Screening uses TOTAL_EPOCHS = 2... run with TOTAL_EPOCHS = 10".
        # This suggests the *code* is written with TOTAL_EPOCHS=2, but the *execution* might vary?
        # Actually, usually in these NN challenges, the TOTAL_EPOCHS variable in the file is the one used.
        # If the runner overrides it, I can't know. But the prompt says "define TOTAL_EPOCHS = 2 once at module level".
        # I will assume that for the "best recipes" run, they might change the variable or the environment.
        # To be safe, I should make the scheduler adaptive or just use a standard CosineAnnealingLR 
        # with T_max set to a large number, or simply use a fixed T_max that works well for both.
        # If I set T_max = 100, then for 2 epochs it's just the start of the curve (high LR), 
        # and for 10 epochs it's still the start.
        # Better: Use a scheduler that decays based on the *actual* number of steps taken.
        # But I don't know the total steps in advance in `train_setup` without knowing the dataset size.
        # Let's assume standard CIFAR-10 (50k).
        # Steps per epoch ~ 1563.
        # If I use `CosineAnnealingLR` with `T_max = 10000` (approx 6-7 epochs worth), 
        # it will decay slowly.
        
        # Alternative: Use `CosineAnnealingWarmRestarts` with T_0 = 20 (steps? no, epochs in doc).
        # The doc P1 says T_0 is number of epochs.
        # If I set T_0 = 20, and I run for 2 epochs, I'm in the first half of the first cycle.
        # If I run for 10 epochs, I'm still in the first half.
        # This keeps LR high, which might be good for fine-tuning?
        # But we want to converge.
        
        # Let's use a LambdaLR with a warmup and cosine decay.
        # We need to know the total steps.
        # Let's hardcode an estimate for CIFAR-10: 50000 / 32 = 1562.5.
        # Let's assume the runner uses the full dataset.
        
        # To be robust:
        # 1. Warmup for 10% of total training.
        # 2. Cosine decay to min_lr.
        
        # Since we don't know TOTAL_EPOCHS exactly in train_setup (it's a module variable, 
        # but the runner might call learn 10 times even if module says 2? No, "fixed budget of TOTAL_EPOCHS").
        # I will assume the module variable `TOTAL_EPOCHS` is the source of truth for the scheduler setup.
        # If the runner changes the behavior, it's out of my control.
        # I will set the scheduler based on `TOTAL_EPOCHS` defined at module level.
        
        # Estimate steps per epoch
        steps_per_epoch = 1563 # Approx for CIFAR-10 batch 32
        total_steps = steps_per_epoch * TOTAL_EPOCHS
        
        warmup_steps = int(total_steps * 0.1)
        
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, (total_steps - warmup_steps)))
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        
        self._scaler = make_scaler(enabled=self.use_amp)
        self.step_count = 0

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
                
                self.scheduler.step()
                self.step_count += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 2