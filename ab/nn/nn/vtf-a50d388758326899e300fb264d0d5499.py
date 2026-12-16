import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
import gc

# --- restored from the model to improve (used but not defined in the design) ---
from torch.amp import autocast, GradScaler

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

# --- restored from the model to improve (used but not defined in the design) ---

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Helper: Wrapper for TorchVision backbones
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", truncate: int = 1, in_channels: int = 3):
        super().__init__()
        # Adapter for channel mismatch (if any, though CIFAR is 3)
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Load model
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        
        # Unwrap and truncate
        layers = []
        for name, module in self.m.named_children():
            if "aux" in name.lower(): 
                continue
            layers.append(module)
        
        # Remove the final classifier (usually the last layer)
        self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

# -------------------------------------------------
# Helper: Adaptive Pooling
# -------------------------------------------------
def adaptive_pool_flatten(x):
    if x.ndim == 4: 
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3: 
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# Net: EfficientNet-B3 with Gated Attention Fusion
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]
        
        # 1. Backbones
        # Use only EfficientNet-B3 (approx 12M params) to stay within 30M limit.
        # The analysis indicated Branch B (B1) was dead weight.
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # 2. Dimension Inference
        # We need to know the output dimensions of the backbone to build the head.
        # We run a dummy forward pass.
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256).to(device)
            feat_a = self.backbone_a(dummy)
            dim_a = feat_a.shape[1]
        
        self.train()
        
        # 3. Fusion Mechanism: Gated Attention on Global Features
        # Instead of simple concatenation (which might just duplicate info if only one backbone),
        # we use a gating mechanism that allows the network to learn to refine the features.
        # Since we have one backbone, we use a "self-gating" or "feature refinement" gate
        # to allow the network to selectively amplify or suppress feature channels before classification.
        
        # Project features to a common dimension (keep it reasonable to save params)
        common_dim = 2048
        self.proj_a = nn.Linear(dim_a, common_dim)
        
        # Gating network: Takes the projected features and outputs a gate
        # This allows the network to learn which features are most relevant.
        self.gate_net = nn.Sequential(
            nn.Linear(common_dim, common_dim // 2),
            nn.ReLU(),
            nn.Linear(common_dim // 2, common_dim)
        )
        
        # 4. Head
        # The final classifier operates on the gated, fused features.
        self.head = nn.Sequential(
            nn.LayerNorm(common_dim),
            nn.Dropout(dropout_prob),
            nn.Linear(common_dim, num_classes)
        )
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Initialize gate network to output 0.5 (balanced) initially
        nn.init.constant_(self.gate_net[-1].bias, 0.0)
        nn.init.xavier_uniform_(self.gate_net[-1].weight, gain=0.01)
        
        # Initialize projections
        nn.init.kaiming_normal_(self.proj_a.weight, mode='fan_in', nonlinearity='relu')
        nn.init.constant_(self.proj_a.bias, 0.0)
        
        # Initialize head
        nn.init.xavier_uniform_(self.head[-1].weight, gain=0.01)
        nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize input to 4D if necessary
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
            
        x = x.to(self.device)
        
        # Extract features
        feat_a = self.backbone_a(x)
        
        # Global Pool
        feat_a = adaptive_pool_flatten(feat_a)
        
        # Project to common dimension
        feat_a_proj = self.proj_a(feat_a)
        
        # Compute Gate
        gate_logits = self.gate_net(feat_a_proj)
        gate = torch.sigmoid(gate_logits)
        
        # Fuse (Refine)
        # Apply the gate to the features
        fused = gate * feat_a_proj
        
        # Classify
        out = self.head(fused)
        
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

        # Ensure no overlap
        backbone_ids = {id(p) for p in backbone_params}
        new_params = [p for p in new_params if id(p) not in backbone_ids]

        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': base_lr},
                {'params': new_params, 'lr': base_lr * 5.0}
            ],
            momentum=momentum,
            weight_decay=1e-4
        )

        self._scaler = make_scaler(enabled=self.use_amp)
        self._scheduler = None
        self._global_step = 0

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)

        # Initialize scheduler on first epoch
        if self._scheduler is None:
            # Estimate steps per epoch. CIFAR-10 has 50k images, batch 32 -> ~1563 steps.
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                # Cosine decay
                if current_step >= total_steps:
                    return 0.0
                progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                import math
                return 0.5 * (1.0 + math.cos(math.pi * progress))

            self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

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

                self._scheduler.step()
                self._global_step += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 1