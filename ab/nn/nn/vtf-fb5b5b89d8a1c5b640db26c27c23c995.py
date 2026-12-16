import torch
import torch.nn as nn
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
    return x.flatten(1) if x.ndim > 3 else x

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
# Multi-Scale Feature Extractor with FPN
# -------------------------------------------------
class MultiScaleFPN(nn.Module):
    def __init__(self, in_channels, out_channels=256, dropout_prob=0.2):
        super().__init__()
        self.dropout_prob = dropout_prob
        
        # Lateral connection: Project input channels to out_channels
        self.lateral_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.lateral_bn = nn.BatchNorm2d(out_channels)
        
        # FPN Pyramid: P4, P5, P6
        # P4 is the base (input resolution, e.g., 8x8)
        # P5 is 4x4
        # P6 is 2x2
        
        # Fusion layers (1x1 convs to reduce channels after addition)
        self.fuse_p4 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.fuse_p5 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.fuse_p6 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        
        # Lateral
        p4 = self.lateral_bn(self.lateral_conv(x))
        p4 = self.act(p4)
        
        # Downsample to P5 and P6
        # Use adaptive max pool to ensure dimensions are at least 1x1
        p5 = torch.nn.functional.adaptive_max_pool2d(p4, (max(1, H // 2), max(1, W // 2)))
        p6 = torch.nn.functional.adaptive_max_pool2d(p4, (1, 1))
        
        # Upsample P5 and P6 to P4 size
        p5_up = nn.functional.interpolate(p5, size=(H, W), mode='bilinear', align_corners=False)
        p6_up = nn.functional.interpolate(p6, size=(H, W), mode='bilinear', align_corners=False)
        
        # Fuse (Sum)
        p4_fused = self.fuse_p4(p4 + p5_up + p6_up)
        p4_fused = self.act(p4_fused)
        p4_fused = self.drop(p4_fused)
        
        # Flatten
        return p4_fused.flatten(1)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.dropout_prob = dropout_prob

        # Backbone: EfficientNet-V2-S
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # The output of EfficientNet-V2-S (truncated) is a 4D tensor (B, 1280, H, W)
        # We apply a Multi-Scale FPN to this feature map.
        self.fpn = MultiScaleFPN(in_channels=1280, out_channels=256, dropout_prob=dropout_prob).to(device)
        
        # Global Average Pooling branch for robustness
        self.gap_proj = nn.Linear(1280, 256)
        
        # Classifier
        # FPN output: 256 * H * W
        # GAP output: 256
        # We need to infer H, W dynamically.
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            H = in_shape[2] if len(in_shape)==4 else in_shape[1]
            W = in_shape[3] if len(in_shape)==4 else in_shape[2]
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout_prob),
            nn.Linear(dim_fused, num_classes)
        )
        self.train()

    def _init_params(self):
        for m in self.fpn.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)
        # Initialize GAP proj
        nn.init.xavier_uniform_(self.gap_proj.weight)
        nn.init.zeros_(self.gap_proj.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # 1. Backbone
        feat_map = self.backbone_a(x) # (B, 1280, H, W)
        
        # 2. Branch 1: FPN
        fpn_feat = self.fpn(feat_map) # (B, 256*H*W)
        
        # 3. Branch 2: GAP
        gap_feat = torch.nn.functional.adaptive_avg_pool2d(feat_map, (1, 1)).flatten(1) # (B, 1280)
        gap_feat = self.gap_proj(gap_feat) # (B, 256)
        
        # 4. Fusion
        fused = torch.cat([fpn_feat, gap_feat], dim=1)
        
        if is_probing: return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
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

TOTAL_EPOCHS = 1