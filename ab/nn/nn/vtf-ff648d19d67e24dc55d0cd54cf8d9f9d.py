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
    
    def _get_param_groups(self, base_lr, momentum):
        # Discriminative learning rates:
        # Backbone A (EffNet-B3): very low LR to preserve pretrained features
        # Backbone B (EffNet-B1): low LR
        # Features (Fractal): medium LR (new layers)
        # Classifier: high LR (new layer)
        
        backbone_a_params = list(self.backbone_a.parameters())
        backbone_b_params = list(self.backbone_b.parameters())
        features_params = list(self.features.parameters())
        classifier_params = list(self.classifier.parameters())
        
        groups = [
            {'params': backbone_a_params, 'lr': base_lr * 0.01, 'momentum': momentum, 'weight_decay': 1e-5},
            {'params': backbone_b_params, 'lr': base_lr * 0.01, 'momentum': momentum, 'weight_decay': 1e-5},
            {'params': features_params, 'lr': base_lr * 0.1, 'momentum': momentum, 'weight_decay': 1e-5},
            {'params': classifier_params, 'lr': base_lr * 1.0, 'momentum': momentum, 'weight_decay': 0.0},
        ]
        return groups

    def train_setup(self, prm):
        self.to(self.device)
        # Use CrossEntropyLoss without label smoothing for one-hot mixup targets
        # because label_smoothing in PyTorch only works with class indices, not one-hot targets.
        self.criterion = nn.CrossEntropyLoss()
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        param_groups = self._get_param_groups(base_lr, momentum)
        
        self.optimizer = torch.optim.SGD(param_groups)
        
        # Schedule: Cosine Annealing with Warmup
        # We assume the total number of epochs is 10 for the schedule definition to be safe.
        # If the actual run is 2 epochs, we will just use the beginning of the schedule.
        self.max_epochs_for_sched = 10
        steps_per_epoch = 1563
        total_steps = self.max_epochs_for_sched * steps_per_epoch
        
        def lr_lambda(step):
            warmup_steps = int(0.1 * total_steps)
            if step < warmup_steps:
                # Linear warmup from 0.1 * lr to lr
                return 0.1 + (step / warmup_steps) * 0.9
            else:
                # Cosine decay from lr to 0.1 * lr
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                return 0.1 + 0.9 * (0.5 * (1 + np.cos(np.pi * progress)))
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.current_step = 0
        
        # EMA
        self.ema_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_params[name] = param.data.clone()
        self.ema_decay = 0.999
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def _update_ema(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_params[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)
        
    def _load_ema(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.ema_params[name])

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        mixup_alpha = 0.2
        
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                
                # Ensure labels are 1D
                if labels.dim() > 1:
                    labels = labels.squeeze()
                
                # Mixup
                if np.random.rand() < 0.5 and inputs.size(0) > 1:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    idx = torch.randperm(inputs.size(0), device=inputs.device)
                    inputs = lam * inputs + (1 - lam) * inputs[idx]
                    one_hot_labels = torch.zeros(inputs.size(0), 10, device=inputs.device)
                    one_hot_labels.scatter_(1, labels.unsqueeze(1), 1.0)
                    one_hot_labels = lam * one_hot_labels + (1 - lam) * one_hot_labels[idx]
                    target = one_hot_labels
                else:
                    target = labels

                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = self.criterion(outputs, target)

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
                    
                self.current_step += 1
                self.scheduler.step()
                
                self._update_ema()

        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()
            
            # Load EMA weights for evaluation
            self._load_ema()
            self.eval()

TOTAL_EPOCHS = 2