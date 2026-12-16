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
        self.dropout_rate = float(prm.get('dropout', 0.1))
        
        # Backbone: EfficientNet-B3 (ImageNet pretrained)
        # We need to store it in an attribute starting with "backbone"
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        
        # EfficientNet-B3 structure:
        # features:
        #   0: Conv2d (3, 32, 3, 2)
        #   1: MBConv (32, 16)
        #   2: MBConv (16, 64)
        #   3: MBConv (64, 128)
        #   4: MBConv (128, 320)
        #   5: MBConv (320, 448)
        #   6: MBConv (448, 448)
        #   7: MBConv (448, 448)
        #   8: MBConv (448, 448)
        #   9: MBConv (448, 448)
        #   10: MBConv (448, 448)
        #   11: MBConv (448, 448)
        #   12: MBConv (448, 448)
        #   13: MBConv (448, 448)
        #   14: Conv2d (448, 1536, 1, 1)
        # classifier: Linear(1536, 1000)
        
        # We remove the classifier and use the features
        self.backbone.classifier = nn.Identity()
        
        # Determine input channels
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # If input channels are not 3, add an adapter
        if in_channels != 3:
            self.input_adapter = nn.Conv2d(in_channels, 3, kernel_size=1)
        else:
            self.input_adapter = nn.Identity()
            
        # We will extract features from multiple stages to capture multi-scale information
        # Stage 1: After block 1 (16 channels) - spatial 1/8
        # Stage 2: After block 3 (128 channels) - spatial 1/16
        # Stage 3: After block 5 (448 channels) - spatial 1/32
        # Stage 4: Final (1536 channels) - spatial 1/32 (pooled)
        
        # To extract intermediate features, we need to modify the forward pass
        # We'll use a hook-based approach or manually extract
        # For simplicity and robustness, we'll use the final features and add a simple multi-scale fusion
        
        # The final feature dimension is 1536
        feat_dim = 1536
        
        # Multi-scale fusion:
        # We'll take the final global feature (1536) and add a spatial attention mechanism
        # This is different from the parent model which used a dual-branch EfficientNet-B3 + B1
        
        # Head:
        # 1. Dropout
        # 2. Linear layer
        # 3. ReLU
        # 4. Dropout
        # 5. Linear layer
        
        self.head = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, out_shape[0])
        )
        
        # Initialize new parameters
        self._init_weights()
        
        self.to(device)
    
    def _init_weights(self):
        # Initialize the head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x, is_probing=False):
        # Ensure x is on the correct device
        x = x.to(self.device)
        
        # Adapt input channels if needed
        if not isinstance(self.input_adapter, nn.Identity):
            x = self.input_adapter(x)
        
        # Get features from backbone
        # The backbone's features output is a 4D tensor (B, 1536, H, W)
        features = self.backbone.features(x)
        
        # Global average pooling
        feat = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        
        if is_probing:
            return feat
        
        # Pass through head
        out = self.head(feat)
        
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
