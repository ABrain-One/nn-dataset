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
        
        # Initialize criterion here to ensure it exists before learn is called
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Discriminative Learning Rates
        base_lr = prm['lr']
        
        # Backbones: Lower LR to preserve pretrained features
        # Features/Classifier: Higher LR to adapt quickly
        backbone_lr = base_lr * 0.1
        feature_lr = base_lr * 0.5
        classifier_lr = base_lr
        
        # Group parameters
        params_a = list(self.backbone_a.parameters())
        params_b = list(self.backbone_b.parameters())
        params_feat = list(self.features.parameters())
        params_cls = list(self.classifier.parameters())

        param_groups = [
            {'params': params_a, 'lr': backbone_lr, 'base_lr': backbone_lr},
            {'params': params_b, 'lr': backbone_lr, 'base_lr': backbone_lr},
            {'params': params_feat, 'lr': feature_lr, 'base_lr': feature_lr},
            {'params': params_cls, 'lr': classifier_lr, 'base_lr': classifier_lr},
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4 # Mild weight decay for stability
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        
        # State for schedule
        self.current_epoch = 0
        self.total_epochs = TOTAL_EPOCHS
        
        # Mixup params
        self.mixup_alpha = 0.2
        
    def _mixup(self, inputs, targets, alpha=0.2):
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
            batch_size = inputs.size()[0]
            # Random permutation
            idx = torch.randperm(batch_size).to(inputs.device)
            
            mixed_inputs = lam * inputs + (1 - lam) * inputs[idx]
            mixed_targets = targets, targets[idx], lam
            return mixed_inputs, mixed_targets
        return inputs, (targets, None, 1.0)

    def _compute_mixup_loss(self, outputs, targets_tuple):
        targets, targets_idx, lam = targets_tuple
        if lam > 0 and targets_idx is not None:
            loss1 = self.criterion(outputs, targets)
            loss2 = self.criterion(outputs, targets_idx)
            return lam * loss1 + (1 - lam) * loss2
        else:
            return self.criterion(outputs, targets)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # Update epoch counter
        self.current_epoch += 1
        
        # Simple Cosine Schedule (robust for few epochs)
        # We assume total epochs is known.
        
        total_epochs = self.total_epochs
        
        # Cosine decay with warmup
        # Warmup for first 10% of steps? Or epochs?
        # Let's do epoch-level warmup + cosine.
        warmup_epochs = max(1, int(0.1 * total_epochs))
        
        if self.current_epoch <= warmup_epochs:
            # Linear warmup
            progress = self.current_epoch / warmup_epochs
            scale = progress
        else:
            # Cosine decay
            if total_epochs > warmup_epochs:
                progress = (self.current_epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            else:
                progress = 0.0
            scale = 0.5 * (1.0 + np.cos(np.pi * progress))
        
        # Apply scale to param groups
        for param_group in self.optimizer.param_groups:
            # We need to store the base LR to scale it
            base_lr = param_group['base_lr']
            param_group['lr'] = base_lr * scale

        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)

                # Mixup
                mixed_inputs, mixed_targets = self._mixup(inputs, labels, self.mixup_alpha)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(mixed_inputs)
                    loss = self._compute_mixup_loss(outputs, mixed_targets)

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

# Define TOTAL_EPOCHS as requested
TOTAL_EPOCHS = 2