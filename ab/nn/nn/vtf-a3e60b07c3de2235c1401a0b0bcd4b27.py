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
        
        # EMA state with dynamic decay
        self.ema_decay_start = 0.99
        self.ema_decay_end = 0.9999
        self.ema_params = None
        self._init_ema()
        
        # Discriminative Learning Rates - tuned for AdamW
        base_lr = prm['lr']  # 0.01
        base_mom = prm['momentum']  # 0.9
        
        # Backbones: low LR to preserve pretrained features
        backbone_lr = base_lr * 0.03  # 0.0003
        # Features: moderate LR for new conv layers
        features_lr = base_lr * 0.5   # 0.005
        # Classifier: full LR
        classifier_lr = base_lr        # 0.01
        
        params = [
            {'params': self.backbone_a.parameters(), 'lr': backbone_lr, 'weight_decay': 0.01},
            {'params': self.backbone_b.parameters(), 'lr': backbone_lr, 'weight_decay': 0.01},
            {'params': self.features.parameters(), 'lr': features_lr, 'weight_decay': 0.01},
            {'params': self.classifier.parameters(), 'lr': classifier_lr, 'weight_decay': 0.0},
        ]
        
        self.optimizer = torch.optim.AdamW(
            params,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Label smoothing - mild for CIFAR-10
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        
        # Schedule state
        self._scaler = make_scaler(enabled=self.use_amp)

    def _init_ema(self):
        self.ema_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_params[name] = param.data.clone()

    @torch.no_grad()
    def _update_ema(self, decay):
        if self.ema_params is None:
            return
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_params:
                self.ema_params[name].mul_(decay).add_(param.data, alpha=1.0 - decay)

    @torch.no_grad()
    def _copy_ema_to_model(self):
        if self.ema_params is None:
            return
        for name, param in self.named_parameters():
            if param.requires_grad and name in self.ema_params:
                param.data.copy_(self.ema_params[name])

    def _get_ema_decay(self, current_epoch, total_epochs):
        # Linearly interpolate EMA decay from start to end
        if total_epochs <= 1:
            return self.ema_decay_end
        frac = min(1.0, current_epoch / total_epochs)
        return self.ema_decay_start + (self.ema_decay_end - self.ema_decay_start) * frac

    def learn(self, train_data):
        if not hasattr(self, '_current_epoch'):
            self._current_epoch = 0
        self._current_epoch += 1
        
        total_epochs = TOTAL_EPOCHS
        current_epoch = self._current_epoch
        if current_epoch > total_epochs:
            current_epoch = total_epochs
        
        # Cosine schedule with linear warmup
        warmup_epochs = max(1, int(0.15 * total_epochs))
        
        for i, param_group in enumerate(self.optimizer.param_groups):
            base_lr = param_group['lr']
            
            if current_epoch <= warmup_epochs:
                frac = current_epoch / warmup_epochs
                param_group['lr'] = base_lr * frac
            else:
                remaining = total_epochs - warmup_epochs
                if remaining > 0:
                    progress = (current_epoch - warmup_epochs) / remaining
                    param_group['lr'] = base_lr * (0.5 * (1 + np.cos(np.pi * progress)))
                else:
                    param_group['lr'] = base_lr * 0.5

        # Dynamic EMA decay
        ema_decay = self._get_ema_decay(current_epoch, total_epochs)
        
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # Augmentation: randomly choose Mixup or CutMix per batch
        mixup_alpha = 0.2
        cutmix_alpha = 1.0
        use_augmentation = True
        
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                
                if use_augmentation:
                    # Randomly choose Mixup or CutMix (50/50)
                    use_cutmix = np.random.random() < 0.5
                    
                    if use_cutmix:
                        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
                        batch_size = inputs.size(0)
                        index = torch.randperm(batch_size).to(self.device)
                        
                        # CutMix
                        W = inputs.size(2)
                        H = inputs.size(3)
                        cut_ratio = np.sqrt(1.0 - lam)
                        cut_w = int(W * cut_ratio)
                        cut_h = int(H * cut_ratio)
                        
                        cx = np.random.randint(W)
                        cy = np.random.randint(H)
                        
                        bbx1 = np.clip(cx - cut_w // 2, 0, W)
                        bby1 = np.clip(cy - cut_h // 2, 0, H)
                        bbx2 = np.clip(cx + cut_w // 2, 0, W)
                        bby2 = np.clip(cy + cut_h // 2, 0, H)
                        
                        inputs[:, :, bbx1:bbx2, bby1:bby2] = inputs[index, :, bbx1:bbx2, bby1:bby2]
                        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
                        
                        labels_a, labels_b = labels, labels[index]
                    else:
                        lam = np.random.beta(mixup_alpha, mixup_alpha)
                        batch_size = inputs.size(0)
                        index = torch.randperm(batch_size).to(self.device)
                        
                        inputs = lam * inputs + (1 - lam) * inputs[index]
                        labels_a, labels_b = labels, labels[index]
                else:
                    lam = 1.0
                    labels_a, labels_b = labels, labels

                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(inputs)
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
                    
                self._update_ema(ema_decay)
                
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()
        
        # Copy EMA weights to model so eval uses them
        self._copy_ema_to_model()

TOTAL_EPOCHS = 2