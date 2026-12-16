import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import math
import torchvision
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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Multi-Scale Cross-Modal Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScale_CrossModal"
        self.use_amp = prm.get("use_amp", False)
        self.prm_dropout = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # EfficientNet-B3 is the primary feature extractor
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # RegNet-Y-400MF provides diverse, complementary features
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # We need to determine the channel counts of the intermediate stages of EfficientNet-B3
        # EfficientNet-B3 stages channels: [32, 16, 40, 80, 192, 384, 768]
        # We will extract features from the last 3 stages (indices 4, 5, 6 in 0-indexed features list)
        # EfficientNet features: 
        # 0: ConvBNAct(3, 32)
        # 1: MBConv(32, 16)
        # 2: MBConv(16, 24)
        # 3: MBConv(24, 40)
        # 4: MBConv(40, 80)
        # 5: MBConv(80, 112) -> Actually B3 is: 32, 16, 24, 40, 80, 112, 192, 320, 512, 768? 
        # Let's check standard EfficientNet-B3:
        # Width multiplier 1.2, Depth 12.
        # Blocks:
        # 0: 32->16 (1x)
        # 1: 16->24 (2x)
        # 2: 24->40 (3x)
        # 3: 40->80 (4x)
        # 4: 80->112 (3x)
        # 5: 112->192 (4x)
        # 6: 192->320 (3x)
        # 7: 320->512 (4x)
        # 8: 512->768 (1x)
        
        # The `features` attribute in torchvision EfficientNet is a Sequential of these blocks.
        # We will use hooks or just run the model partially.
        # To keep it simple and robust, we will extract the final feature map (768 channels) 
        # and also a mid-level feature map.
        
        # However, accessing specific intermediate layers of torchvision EfficientNet is tricky 
        # because it's a single Sequential.
        # A safer approach: Use the final output of the backbone (768 channels) and 
        # a separate lightweight CNN branch for local features.
        
        # Let's refine the strategy:
        # 1. EfficientNet-B3 final global vector (768d)
        # 2. RegNet-Y-400MF final global vector (200d)
        # 3. A new lightweight CNN branch (Fractal-like but simpler) on the input to capture fine-grained local features that the pretrained backbones might smooth out or miss due to downscaling.
        
        # The "Fractal" units in the model to improve were found to be dead weight when applied to already-pooled features.
        # But applying a lightweight CNN to the *input* (or early features) to provide high-res local context is different.
        # Let's build a simple local feature extractor: 3 -> 64 -> 128, with pooling.
        
        self.local_features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(4) # Output 128 x 4 x 4 = 2048
        )
        
        # Fusion Network:
        # Inputs: 
        # - f_a (768)
        # - f_b (200)
        # - f_local (2048)
        # Total: 3016
        
        # We use a small MLP to fuse these.
        # The model to improve used a single Linear layer. 
        # A small MLP with dropout might generalize better or allow non-linear interaction.
        # Also, we will add a "bilinear" interaction term? 
        # Let's stick to a 2-layer MLP for the head, with dropout.
        
        # We need to infer dimensions dynamically to be safe, but we know them.
        # EfficientNet-B3: 768
        # RegNet-Y-400MF: 200 (from docs: 200 channels at end)
        # Local: 2048
        
        # Let's verify RegNet-Y-400MF output channels.
        # RegNetY_400MF: 
        # Stem: 32
        # Stage 1: 32
        # Stage 2: 64
        # Stage 3: 128
        # Stage 4: 256
        # Head: 200? No, the final conv is 200.
        # Actually, torchvision RegNetY_400MF ends with a 200-channel conv.
        
        # Let's do dynamic inference to be 100% sure.
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Get features
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_l = self.local_features(dummy).flatten(1)
            
            dim_fused = f_a.shape[1] + f_b.shape[1] + f_l.shape[1]
            
            # Build Fusion Head
            # Layer 1: Project to 512
            self.fusion = nn.Sequential(
                nn.Linear(dim_fused, 512),
                nn.BatchNorm1d(512),
                nn.GELU(),
                nn.Dropout(p=self.prm_dropout),
                nn.Linear(512, num_classes)
            )
            
            # Initialize weights
            for m in self.fusion.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            
            # Initialize local features
            for m in self.local_features.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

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
        
        # 1. EfficientNet-B3
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. RegNet-Y-400MF
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # 3. Local Features
        f_l = self.local_features(x).flatten(1)
        
        fused = torch.cat([f_a, f_b, f_l], dim=1)
        
        if is_probing: return fused
        
        return self.fusion(fused)
    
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

TOTAL_EPOCHS = 1
