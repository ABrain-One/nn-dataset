import torch
import torch.nn as nn
import numpy as np
import gc
import math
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
# Net (Multi-Scale EfficientNet-B3 Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_EfficientNetB3"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Load EfficientNet-B3. We truncate the final head (fc) to get the feature extractor.
        # EfficientNet-B3 structure:
        # self.features (Sequential)
        # self.avgpool (AdaptiveAvgPool2d)
        # self.classifier (Sequential: Dropout, Linear)
        # We want to keep self.features and self.avgpool.
        
        # The TorchVision wrapper with truncate=1 removes the last child.
        # If we load "efficientnet_b3", children are: features, avgpool, classifier.
        # truncate=1 removes classifier. We are left with features, avgpool.
        # Forward pass of this wrapper returns the output of avgpool (B, 1536, 1, 1).
        
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # We will manually access the features of the backbone to extract multi-scale features.
        # The features of EfficientNet are in self.backbone_a.m[0] (since m is Sequential(features, avgpool)).
        # Let's verify: TorchVision stores the truncated model in self.m.
        # self.backbone_a.m is nn.Sequential(self.m_original.features, self.m_original.avgpool).
        
        # We define a helper to extract features from specific stages.
        # EfficientNet-B3 features:
        # 0: Conv2d (3 -> 32)
        # 1: MBConv (32 -> 16)
        # 2: MBConv (16 -> 24)
        # 3: MBConv (24 -> 40)
        # 4: MBConv (40 -> 80)
        # 5: MBConv (80 -> 112)
        # 6: MBConv (112 -> 112)
        # 7: MBConv (112 -> 112)
        # 8: MBConv (112 -> 112)
        # 9: MBConv (112 -> 112)
        # 10: MBConv (112 -> 160)
        # 11: MBConv (160 -> 176)
        # 12: MBConv (176 -> 240)
        # 13: MBConv (240 -> 256)
        # 14: Conv2d (256 -> 1536)
        
        # We will extract features from indices:
        # - 3 (after 4th block, ~56x56)
        # - 7 (after 8th block, ~28x28)
        # - 11 (after 12th block, ~14x14)
        # - 13 (after 14th block, ~7x7)
        # And the final pooled output (1x1).
        
        # To make this robust, we will define a small module that takes the input, runs it through the backbone features,
        # and captures intermediate outputs.
        
        self.extractor = EfficientNetExtractor(self.backbone_a.m[0])
        
        # Fusion Head
        # We will collect features from 5 scales.
        # Scales: 56x56 (24ch), 28x28 (40ch), 14x14 (160ch), 7x7 (256ch), 1x1 (1536ch).
        # We will pool each to 1x1 and concatenate.
        # Total dim: 24 + 40 + 160 + 256 + 1536 = 2016.
        
        # Let's refine the channel counts based on standard EfficientNet-B3.
        # Stage 1 (idx 1): 16
        # Stage 2 (idx 2): 24
        # Stage 3 (idx 3): 40
        # Stage 4 (idx 4): 80
        # Stage 5 (idx 5-9): 112
        # Stage 6 (idx 10-12): 160-240
        # Stage 7 (idx 13): 256
        # Final Conv (idx 14): 1536
        
        # Let's pick specific indices to capture diverse spatial info.
        # We will use indices: 2 (24ch), 4 (80ch), 9 (112ch), 13 (256ch), and final (1536ch).
        # Wait, index 13 is the last MBConv. Index 14 is the final 1x1 conv.
        
        # Let's just probe the dimensions dynamically to be safe.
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

        # Classifier with Dropout
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(dim_fused, num_classes)
        )
        self.train()

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get multi-scale features
        feats = self.extractor(x)
        
        # Pool each to global vector
        pooled_feats = [adaptive_pool_flatten(f) for f in feats]
        
        # Concatenate
        fused = torch.cat(pooled_feats, dim=1)
        
        if is_probing: return fused
        return self.classifier(fused)
    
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

class EfficientNetExtractor(nn.Module):
    def __init__(self, features_seq):
        super().__init__()
        self.features = features_seq
        # We will capture outputs from indices: 2, 4, 9, 13, and the final output of features (which is 1536ch, 7x7)
        # Wait, the final output of features is 1536x7x7.
        # The backbone wrapper includes avgpool.
        # So self.backbone_a(x) gives 1536x1x1.
        # We want 1536x1x1 as one of the features too.
        
        self.capture_indices = [2, 4, 9, 13]
        
    def forward(self, x):
        outs = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.capture_indices:
                outs.append(x)
        # Add the final feature map (before avgpool)
        outs.append(x)
        
        # We also want the globally pooled version of the final feature map?
        # The backbone wrapper does avgpool.
        # If we just use the 7x7 map and pool it in the Net, it's equivalent.
        # But let's also grab the output of the backbone wrapper for the "final" pooled feature?
        # Actually, pooling the 7x7 map to 1x1 is exactly what avgpool does.
        # So the last item in outs (7x7, 1536ch) when pooled becomes the standard feature.
        
        return outs

TOTAL_EPOCHS = 1
