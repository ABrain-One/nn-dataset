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


def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

TOTAL_EPOCHS = 1

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get('use_amp', False)
        dropout_rate = float(prm.get('dropout', 0.2))
        
        # --- Backbones ---
        # Using EfficientNet-B2 and ResNet-18.
        # EfficientNet-B2: ~8.6M params
        # ResNet-18: ~11.7M params
        # Total: ~20.3M. Safe.
        
        self.backbone_a = torchvision.models.efficientnet_b2(weights="DEFAULT")
        self.backbone_a.classifier = nn.Identity()
        
        self.backbone_b = torchvision.models.resnet18(weights="DEFAULT")
        self.backbone_b.fc = nn.Identity()
        
        # Move backbones to device immediately to avoid type mismatches during dimension inference
        self.backbone_a.to(device)
        self.backbone_b.to(device)

        # --- Dimension Inference ---
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        # Use a small dummy tensor on the correct device
        dummy = torch.zeros(1, C, 224, 224).to(device)
        
        with torch.no_grad():
            # EfficientNet returns a dict or tensor depending on version
            f_a = self.backbone_a(dummy)
            if isinstance(f_a, dict): 
                f_a = f_a['out']
            f_b = self.backbone_b(dummy)
            
            # Flatten them
            f_a_flat = f_a.flatten(1)
            f_b_flat = f_b.flatten(1)
            
            dim_a = f_a_flat.shape[1]
            dim_b = f_b_flat.shape[1]
            
        self.dim_a = dim_a
        self.dim_b = dim_b
        
        # --- Fusion Head ---
        # We use a "Gated Fusion" approach.
        common_dim = 512
        
        # Projection layers (New params, high LR)
        self.proj_a = nn.Linear(dim_a, common_dim)
        self.proj_b = nn.Linear(dim_b, common_dim)
        
        # Gating mechanism
        # Gate input: concat of projected features
        self.gate_net = nn.Sequential(
            nn.Linear(common_dim * 2, common_dim),
            nn.Sigmoid()
        )
        
        # Fusion MLP
        self.fusion_head = nn.Sequential(
            nn.Linear(common_dim, common_dim),
            nn.BatchNorm1d(common_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(common_dim, out_shape[0])
        )
        
        # Move all new layers to device
        self.proj_a.to(device)
        self.proj_b.to(device)
        self.gate_net.to(device)
        self.fusion_head.to(device)
        
        # Scaler for AMP
        self._scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        
        # Extract features
        f_a = self.backbone_a(x)
        if isinstance(f_a, dict):
            f_a = f_a['out']
        f_a = f_a.flatten(1)
        
        f_b = self.backbone_b(x)
        f_b = f_b.flatten(1)
        
        # Project to common space
        p_a = self.proj_a(f_a)
        p_b = self.proj_b(f_b)
        
        # Compute Gate
        gate_input = torch.cat([p_a, p_b], dim=1)
        gate = self.gate_net(gate_input)
        
        # Gated Fusion: Weighted sum
        fused = gate * p_a + (1.0 - gate) * p_b
        
        # Classification
        out = self.fusion_head(fused)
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