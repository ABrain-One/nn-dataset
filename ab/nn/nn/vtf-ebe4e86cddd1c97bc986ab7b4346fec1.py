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
        
        # 1. Define Parameter Groups with Discriminative Learning Rates
        # Backbone A (EffNet-B3): Lower LR to preserve features
        # Backbone B (EffNet-B1): Lower LR to preserve features
        # Features (New Conv Blocks): Higher LR to adapt quickly
        # Classifier (New Head): Highest LR to converge fast
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        # We scale down the base LR for backbones significantly.
        # The base LR 0.01 is quite high for pretrained backbones.
        # We use 0.01 for new layers, 0.001 for backbones.
        
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters())
        params_feat = list(self.features.parameters())
        params_cls = list(self.classifier.parameters())
        
        # Ensure no overlap
        param_ids = set()
        def unique_params(params):
            out = []
            for p in params:
                if id(p) not in param_ids:
                    out.append(p)
                    param_ids.add(id(p))
            return out

        group_a = unique_params(params_a)
        group_b = unique_params(params_b)
        group_feat = unique_params(params_feat)
        group_cls = unique_params(params_cls)

        # Discriminative LRs
        # Backbones: 10% of base
        # Features: 50% of base (conservative for new convs)
        # Classifier: 100% of base (needs to learn fast)
        
        param_groups = [
            {'params': group_a, 'lr': base_lr * 0.1},
            {'params': group_b, 'lr': base_lr * 0.1},
            {'params': group_feat, 'lr': base_lr * 0.5},
            {'params': group_cls, 'lr': base_lr},
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=0.0 # No weight decay initially, rely on label smoothing
        )

        # 2. Label Smoothing Cross Entropy
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # 3. Scheduler: Cosine Annealing with Warmup
        # We need to know total steps.
        # train_data is passed in learn. We can estimate or set scheduler per epoch.
        # Since learn is called per epoch, we can use a global step counter.
        
        self.global_step = 0
        
        # Use TOTAL_EPOCHS defined at module level for the schedule horizon.
        # If TOTAL_EPOCHS is 2, we decay over 2 epochs.
        # If TOTAL_EPOCHS is 10, we decay over 10 epochs.
        
        # Estimate steps per epoch. CIFAR-10 has 50000 samples. Batch size is 32.
        # Steps per epoch = 50000 / 32 = 1562.5 -> 1563 steps.
        steps_per_epoch = 1563
        self.max_steps = TOTAL_EPOCHS * steps_per_epoch
        
        def lr_lambda(step):
            # Warmup for first 10% of steps
            warmup_steps = int(0.1 * self.max_steps)
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            else:
                # Cosine decay to near 0
                progress = (step - warmup_steps) / float(max(1, self.max_steps - warmup_steps))
                # Clamp progress to [0, 1] to avoid negative cosine if step > max_steps
                progress = min(max(progress, 0.0), 1.0)
                return 0.5 * (1.0 + np.cos(np.pi * progress))
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        
        # 4. EMA (Exponential Moving Average)
        # We will maintain an EMA copy of the model parameters.
        # We need to update EMA after each step.
        
        self.ema_shadow = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name] = param.data.clone()
        
        self.ema_decay = 0.999

        self._scaler = make_scaler(enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # Mixup / CutMix helpers
        def mixup_data(x, y, alpha=0.2):
            if alpha > 0.:
                lam = np.random.beta(alpha, alpha)
            else:
                lam = 1.
            batch_size = x.size()[0]
            index = torch.randperm(batch_size).to(x.device)
            mixed_x = lam * x + (1 - lam) * x[index, :]
            y_a, y_b = y, y[index]
            return mixed_x, y_a, y_b, lam

        def mixup_criterion(criterion, pred, y_a, y_b, lam):
            return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                
                # Apply Mixup
                inputs, labels_a, labels_b, lam = mixup_data(inputs, labels, alpha=0.2)
                
                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)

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

                # Update Scheduler
                self.scheduler.step()
                self.global_step += 1

                # Update EMA
                with torch.no_grad():
                    for name, param in self.named_parameters():
                        if param.requires_grad and name in self.ema_shadow:
                            self.ema_shadow[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

            # IMPORTANT: The evaluation uses the model in eval mode.
            # If we use EMA, we should swap the parameters to the EMA parameters 
            # before evaluation, or just keep the current parameters if we don't want to swap.
            # Usually, EMA weights are better. 
            # However, the framework calls `model.eval()` and then forward.
            # If we overwrite `self.parameters()` with EMA weights, the next `learn` call 
            # (if any) would start from EMA weights? No, the optimizer holds the original params.
            # If we swap, the optimizer's param groups point to the original tensors.
            # We should swap back for the next training step, OR just keep the EMA in separate buffers 
            # and assume the evaluator uses the current weights.
            
            # Standard practice: If using EMA, you evaluate with EMA weights.
            # Since we don't control the eval call directly (it's external), 
            # and the prompt says "model is evaluated in eval mode after every learn call",
            # we should ensure the model's weights are the EMA weights at the end of `learn`.
            
            # But if we overwrite the model weights with EMA weights, the optimizer state (momentum buffers) 
            # is still associated with the original tensors? No, `param.data` is what the optimizer updates.
            # If we copy EMA to `param.data`, the next step will start from EMA weights.
            # This is effectively "training with EMA initialized weights" for the next step, 
            # which is a valid strategy (sometimes called EMA-training).
            
            # Let's copy EMA weights to the model parameters so that evaluation sees them.
            # And since the optimizer holds references to these tensors, the next step will 
            # use these weights as the starting point.
            
            with torch.no_grad():
                for name, param in self.named_parameters():
                    if param.requires_grad and name in self.ema_shadow:
                        param.data.copy_(self.ema_shadow[name])

# -------------------------------------------------
# Module Level Constants
# -------------------------------------------------
TOTAL_EPOCHS = 2