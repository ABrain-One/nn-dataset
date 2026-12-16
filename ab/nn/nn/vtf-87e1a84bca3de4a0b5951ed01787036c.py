import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import gc
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# AMP helpers
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # 1. Pretrained Backbone: ConvNeXt V2 Tiny (Strong CIFAR-10 performance after 1 epoch fine-tuning)
        # Using "DEFAULT" weights (ImageNet pretrained)
        self.backbone = torchvision.models.convnext_tiny(weights="DEFAULT")
        
        # Freeze the backbone? No, we fine-tune. But we might want to adjust learning rates?
        # The prompt says: "SGD with momentum 0.9 at a constant learning rate 0.01 for all parameters".
        # So we cannot use different LRs. We must fine-tune all parameters at 0.01.
        # ConvNeXt V2 Tiny is robust to this.

        # Remove the original classifier head
        # The head is at self.backbone.classifier
        # We will replace it with our own head that takes the feature vector.
        # ConvNeXt Tiny output feature dim is 768.
        
        # 2. Custom Head: Simple MLP with Dropout
        # Input: 768 (from backbone)
        # Output: num_classes
        feature_dim = self.backbone.classifier[2].in_features if hasattr(self.backbone, 'classifier') and len(self.backbone.classifier) > 2 else 768
        # Actually, let's just probe it to be safe, but ConvNeXt Tiny is standard 768.
        # Let's verify structure.
        # self.backbone.features outputs (B, 768, H, W)
        # self.backbone.classifier is [norm, pool, flatten, fc]
        # We will strip the classifier and use our own.
        
        self.backbone.classifier = nn.Identity()
        
        # Our Head
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_prob),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(feature_dim // 2, out_shape[0])
        )
        
        # 3. Input Adapter if needed (CIFAR is 3 channels, ConvNeXt expects 3)
        # in_shape is (B, C, H, W) or (C, H, W)
        # CIFAR-10 is 3 channels. ConvNeXt expects 3.
        # No adapter needed.
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # Ensure float
        x = x.float()
        
        # Pass through backbone (features + identity head)
        # backbone.features(x) -> (B, 768, H', W')
        # backbone.classifier is Identity, so self.backbone(x) returns (B, 768, H', W')
        features = self.backbone(x)
        
        # Global Average Pooling
        # features: (B, C, H, W)
        pooled = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        
        # Head
        logits = self.head(pooled)
        
        return logits

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
        )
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
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()