import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# AMP Helpers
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
        self.pattern = "ConvNeXt_Stage_Fusion"
        self.use_amp = prm.get("use_amp", False)
        self.dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbone Selection ---
        # We use ConvNeXt-Tiny. It is a modern architecture with SE blocks and large kernels.
        # It has ~28M parameters, which is close to the limit, so we must be careful.
        # ConvNeXt-Tiny has 4 stages: 96, 192, 384, 768 channels.
        # We will fuse the outputs of Stage 1, 2, and 3 to capture multi-scale features.
        # This is different from the previous design which used 3 separate backbones.
        
        # Load ConvNeXt Tiny
        self.backbone = torchvision.models.convnext_tiny(weights="DEFAULT")
        
        # We need to extract features from intermediate layers.
        # ConvNeXt structure:
        # features[0]: Conv2d(3, 96, kernel_size=4, stride=4)  -> Stem
        # features[1]: ConvNeXtBlock (Stage 1)
        # features[2]: Downsample (Stride 2)
        # features[3]: ConvNeXtBlock (Stage 2)
        # features[4]: Downsample (Stride 2)
        # features[5]: ConvNeXtBlock (Stage 3)
        # features[6]: Downsample (Stride 2)
        # features[7]: ConvNeXtBlock (Stage 4)
        
        # To save parameters and ensure we stay under 30M, we will:
        # 1. Use the full ConvNeXt-Tiny backbone (28.5M params).
        # 2. Add a small fusion head.
        # Total params will be ~28.6M, which is under 30M.
        
        # We need to modify the forward pass to get intermediate features.
        # We will create a custom forward that hooks into the stages.
        
        # For simplicity and robustness, we will use a custom wrapper that
        # processes the input through the stem and stages manually.
        
        # Extract components from the loaded backbone
        # The stem is the first layer in the features list
        self.stem = self.backbone.features[0]
        
        # Stage 1 is features[1]
        self.stage1 = self.backbone.features[1]
        
        # Stage 2 is features[3] (after downsample at [2])
        self.stage2 = self.backbone.features[3]
        
        # Stage 3 is features[5] (after downsample at [4])
        self.stage3 = self.backbone.features[5]
        
        # We also need the downsample layers to connect the stages
        self.down1 = self.backbone.features[2]
        self.down2 = self.backbone.features[4]
        self.down3 = self.backbone.features[6]
        
        # We also need the final downsample and stage 4 if we wanted to use it, 
        # but for fusion we stop at stage 3.
        
        # Feature dimensions:
        # Stage 1: 96 channels
        # Stage 2: 192 channels
        # Stage 3: 384 channels
        
        # We will fuse Stage 1, 2, and 3.
        # Adaptive average pool each to 1x1, then concatenate.
        # Dim = 96 + 192 + 384 = 672
        
        # Add a small MLP head
        self.head = nn.Sequential(
            nn.Linear(672, 256),
            nn.GELU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(256, out_shape[0])
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = x.to(self.device)
        
        # Stem
        x = self.stem(x)
        
        # Stage 1
        x = self.stage1(x)
        f1 = x
        p1 = F.adaptive_avg_pool2d(f1, (1, 1)).flatten(1)
        
        # Downsample 1
        x = self.down1(x)
        
        # Stage 2
        x = self.stage2(x)
        f2 = x
        p2 = F.adaptive_avg_pool2d(f2, (1, 1)).flatten(1)
        
        # Downsample 2
        x = self.down2(x)
        
        # Stage 3
        x = self.stage3(x)
        f3 = x
        p3 = F.adaptive_avg_pool2d(f3, (1, 1)).flatten(1)
        
        # Optional: Use Stage 4 for final classification?
        # The previous design used 3 backbones. This uses 1 backbone with multi-scale fusion.
        # We can also add Stage 4 features if we want, but 3 scales is often sufficient.
        # Let's stick to 3 scales to keep the head small.
        
        fused = torch.cat([p1, p2, p3], dim=1)
        
        if is_probing:
            return fused
            
        return self.head(fused)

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