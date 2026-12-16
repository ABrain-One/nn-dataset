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


TOTAL_EPOCHS = 1

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        self.dropout_p = float(prm.get("dropout", 0.1))
        
        # Initialize backbones
        # EfficientNet-B3: Output 1536
        # EfficientNet-B2: Output 1408
        self.backbone_a = torchvision.models.efficientnet_b3(weights="DEFAULT")
        self.backbone_b = torchvision.models.efficientnet_b2(weights="DEFAULT")
        
        # Remove heads to get feature vectors
        self.backbone_a.classifier = nn.Identity()
        self.backbone_b.classifier = nn.Identity()
        
        # Dimension check:
        # B3: 1536
        # B2: 1408
        dim_a = 1536
        dim_b = 1408
        total_dim = dim_a + dim_b
        
        # Determine number of classes
        num_classes = int(out_shape) if isinstance(out_shape, (int, torch.Size)) else out_shape[-1]
        
        # Fusion Module
        # We use a small MLP to fuse the global features.
        # We also use dropout as required.
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, num_classes)
        )
        
        # Initialize new parameters
        self._init_weights()
        
        # Move to device
        self.to(device)

    def _init_weights(self):
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # Backbones expect (B, 3, H, W)
        # CIFAR-10 is 32x32. EfficientNet handles this via adaptive pooling.
        
        # Get features
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Flatten if necessary (should be 1D from Identity classifier)
        feat_a = feat_a.flatten(1)
        feat_b = feat_b.flatten(1)
        
        # Fuse
        fused = torch.cat([feat_a, feat_b], dim=1)
        out = self.fusion(fused)
        
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P13 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P4 B (record + recipe) this gives exactly its two groups.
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
            # We assume the total number of epochs is defined by the module-level constant TOTAL_EPOCHS.
            # If the actual run is longer, the LR will hit 0. If shorter, it stays higher.
            # This is a trade-off required by the fixed TOTAL_EPOCHS definition.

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