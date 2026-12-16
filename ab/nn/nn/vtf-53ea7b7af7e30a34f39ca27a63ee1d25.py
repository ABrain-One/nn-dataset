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
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get('use_amp', False)
        dropout_p = float(prm.get('dropout', 0.1))
        
        # 1. Backbones
        # EfficientNet-B0: Strong features, relatively light. ~5.3M params.
        self.backbone_a = torchvision.models.efficientnet_b0(weights="DEFAULT")
        # Remove the classification head to get features
        self.backbone_a.classifier = nn.Identity()
        
        # ResNet-50: Deep residual features. ~25.6M params.
        self.backbone_b = torchvision.models.resnet50(weights="DEFAULT")
        # Remove the classification head
        self.backbone_b.fc = nn.Identity()
        
        # Total backbone params: ~30.9M.
        # This exceeds the 30M limit if we just count raw params.
        # Let's swap ResNet-50 for ResNet-18 (~11.7M) to be safe.
        # EfficientNet-B0 (5.3M) + ResNet-18 (11.7M) = 17M.
        # This leaves ~13M for the fusion/head.
        
        self.backbone_b = torchvision.models.resnet18(weights="DEFAULT")
        self.backbone_b.fc = nn.Identity()
        
        # Feature dimensions
        # EfficientNet-B0 features: 1280
        # ResNet-18 features: 512
        feat_a_dim = 1280
        feat_b_dim = 512
        total_dim = feat_a_dim + feat_b_dim
        
        # 2. Fusion Module
        # We use a "Cross-Modal Attention" style fusion.
        # Instead of simple concat + MLP, we project both to a common space,
        # compute attention weights based on similarity, and fuse.
        
        # Projection to common dimension (e.g., 512)
        proj_dim = 512
        self.proj_a = nn.Linear(feat_a_dim, proj_dim)
        self.proj_b = nn.Linear(feat_b_dim, proj_dim)
        
        # Attention mechanism
        # We compute a weighted sum. The weights are derived from the features themselves.
        # Let z_a = proj_a(f_a), z_b = proj_b(f_b)
        # We compute a scalar weight w for f_a and (1-w) for f_b?
        # Or better: Element-wise gating.
        
        # Let's use a gating network that takes the concatenated projected features
        # and outputs a gate vector of size proj_dim.
        gate_input_dim = proj_dim * 2
        self.gate_net = nn.Sequential(
            nn.Linear(gate_input_dim, proj_dim),
            nn.Sigmoid()
        )
        
        # 3. Classifier Head
        # Input: proj_dim (512)
        # Hidden: 256
        # Output: out_shape[0]
        
        self.head = nn.Sequential(
            nn.BatchNorm1d(proj_dim),
            nn.Dropout(dropout_p),
            nn.Linear(proj_dim, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_p),
            nn.Linear(256, out_shape[0])
        )
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x is [B, 3, 256, 256]
        # EfficientNet-B0 expects input, outputs features [B, 1280, 1, 1]
        # ResNet-18 expects input, outputs features [B, 512, 1, 1]
        
        f_a = self.backbone_a(x)  # [B, 1280, 1, 1]
        f_a = f_a.flatten(1)      # [B, 1280]
        
        f_b = self.backbone_b(x)  # [B, 512, 1, 1]
        f_b = f_b.flatten(1)      # [B, 512]
        
        # Project
        z_a = self.proj_a(f_a)    # [B, 512]
        z_b = self.proj_b(f_b)    # [B, 512]
        
        # Gate
        z_cat = torch.cat([z_a, z_b], dim=1)  # [B, 1024]
        gate = self.gate_net(z_cat)           # [B, 512]
        
        # Fuse
        # The gate modulates the combined features.
        # We can interpret this as: fused = gate * z_a + (1 - gate) * z_b
        # Or simply: fused = z_a * gate + z_b * (1 - gate)
        # Let's use a more direct fusion:
        # fused = z_a * gate + z_b
        # Actually, standard gating:
        # Let's stick to a simple weighted sum where the weight is the gate.
        # But the gate is 512-dim.
        # Let's do: fused = z_a * gate + z_b * (1 - gate)
        # This ensures the output is a convex combination of the projected features.
        
        fused = z_a * gate + z_b * (1.0 - gate)
        
        # Head
        out = self.head(fused)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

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

        if self._scheduler is None:
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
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
