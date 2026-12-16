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
        # Use Label Smoothing for better generalization
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        # 1. Identify Parameter Groups
        # We apply Layer-wise Learning Rate Decay (LLRD) to the backbones.
        # Early layers get lower LR, later layers get higher LR.
        # The new head and features get the highest LR (base_lr).
        
        backbone_a_layers = list(self.backbone_a.m.children())
        backbone_b_layers = list(self.backbone_b.m.children())
        
        # EfficientNet structures vary slightly, but generally have a 'features' module and 'classifier'.
        # Since we truncated the classifier in TorchVision, we just iterate over remaining modules.
        # We will group parameters by their module index to apply decay.
        
        # Helper to get params for a specific module
        def get_params(module):
            return list(module.parameters())
        
        # Initialize groups
        param_groups = []
        
        # Process Backbone A (EfficientNet-B3)
        # We assume the layers are in order. We apply decay factor 0.75 per layer index from end to start?
        # P3 says: "progressively smaller learning rates to earlier (lower) layers".
        # So Layer 0 (start) has lowest LR. Layer N (end) has higher LR.
        # Scale for layer i: decay^(N - 1 - i) is wrong if we want early layers low.
        # P3 Table: layer_0 (early) -> decay^num_layers (lowest). layer_N (head) -> 1.0.
        # So for layer i (0 to N-1), scale = decay^(N-1-i).
        
        num_a = len(backbone_a_layers)
        decay = 0.75
        for i, layer in enumerate(backbone_a_layers):
            # i=0 is first layer. i=num-1 is last layer.
            # We want i=0 to have low LR.
            # Scale = decay^(num_a - 1 - i)
            scale = decay ** (num_a - 1 - i)
            # If scale is very small, it might be too small. Let's clamp or just use it.
            # Also, we want the "new" head to be base_lr (scale 1.0).
            # So backbone last layer should be close to base_lr but slightly lower?
            # Actually, usually the last layer of backbone is treated as part of the "adaptation".
            # Let's just assign groups.
            params = get_params(layer)
            if params:
                param_groups.append({
                    'params': params,
                    'lr': base_lr * scale
                })

        # Process Backbone B (EfficientNet-B1)
        num_b = len(backbone_b_layers)
        for i, layer in enumerate(backbone_b_layers):
            scale = decay ** (num_b - 1 - i)
            params = get_params(layer)
            if params:
                param_groups.append({
                    'params': params,
                    'lr': base_lr * scale
                })

        # Process New Features (Fractal Units)
        # These are new, so they should learn fast. Let's give them base_lr.
        features_params = list(self.features.parameters())
        if features_params:
            param_groups.append({
                'params': features_params,
                'lr': base_lr
            })

        # Process Classifier (Head)
        classifier_params = list(self.classifier.parameters())
        if classifier_params:
            param_groups.append({
                'params': classifier_params,
                'lr': base_lr
            })

        # Add weight decay for non-bias/non-norm parameters
        # Simple heuristic: apply weight_decay to Conv/Linear weights, not biases.
        # For simplicity and stability with SGD+Momentum, we can just add a small global weight decay
        # or specific to these groups. P3 suggests 0.05 for AdamW, but we are using SGD.
        # Let's use 1e-4 weight decay for all groups as a mild regularizer.
        
        final_groups = []
        for group in param_groups:
            final_groups.append({
                'params': group['params'],
                'lr': group['lr'],
                'weight_decay': 1e-4
            })

        self.optimizer = torch.optim.SGD(
            final_groups,
            momentum=momentum
        )
        
        # 2. Setup Scheduler
        # Estimate steps. CIFAR-10: 50,000 images / 32 batch size = 1563 steps/epoch.
        steps_per_epoch = 1563
        total_steps = TOTAL_EPOCHS * steps_per_epoch
        warmup_steps = int(0.1 * total_steps) # 10% warmup
        
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, warmup_steps))
            # Cosine decay
            if current_step >= total_steps:
                return 0.0
            progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            import math
            # Cosine from 1.0 to 0.0
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        
        self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        self._scaler = make_scaler(enabled=self.use_amp)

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
                
                # Step scheduler per batch
                self._scheduler.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 2