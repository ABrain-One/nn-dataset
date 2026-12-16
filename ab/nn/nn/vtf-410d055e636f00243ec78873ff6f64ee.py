import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# TorchVision wrapper
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Robust model loading
        if hasattr(torchvision.models, "get_model"):
            try:
                self.m = torchvision.models.get_model(model, weights=weights)
            except Exception:
                # Fallback if get_model fails or model name is not recognized by it
                self.m = torchvision.models.__dict__[model](weights=weights)
        else:
            # Older torchvision versions
            try:
                self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
            except Exception:
                # If 'pretrained' arg fails, try 'weights'
                self.m = torchvision.models.__dict__[model](weights=weights)
                
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))


def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 1 else x


def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}


# -------------------------------------------------
# Depthwise-Separable Conv Block
# -------------------------------------------------
class SepConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout_prob=0.0):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.drop(x)
        return x


class SepCNN(nn.Module):
    """Lightweight depthwise-separable CNN from raw input."""
    def __init__(self, in_ch, dropout_prob):
        super().__init__()
        self.net = nn.Sequential(
            SepConvBlock(in_ch, 48, stride=2, dropout_prob=dropout_prob),
            SepConvBlock(48, 96, stride=2, dropout_prob=dropout_prob),
            SepConvBlock(96, 192, stride=2, dropout_prob=dropout_prob),
            SepConvBlock(192, 192, stride=2, dropout_prob=dropout_prob),
        )

    def forward(self, x):
        return self.net(x)


# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.2))
        self.label_smoothing = 0.1

        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]

        # Three diverse backbones
        # Note: Using standard torchvision names that are widely supported
        self.backbone_eff = TorchVision("efficientnet_b2", in_channels=3).to(device)
        self.backbone_regnet = TorchVision("regnet_x_800mf", in_channels=3).to(device)
        # Replacing mobilenetv3_large_100 with mobilenet_v2 which is more universally available in older/newer versions
        # Or we can just use another backbone. Let's stick to a reliable one.
        # Actually, let's use 'convnext_tiny' or 'resnet50' if we want variety, but let's keep it simple and robust.
        # 'mobilenet_v2' is a safe bet.
        self.backbone_mob = TorchVision("mobilenet_v2", in_channels=3).to(device)

        # Lightweight separable CNN from raw input
        self.sep_cnn = SepCNN(C, dropout_prob).to(device)

        # Infer dimensions
        self._infer(in_shape, out_shape[0])

        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _infer(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, device=self.device)
            d_eff = adaptive_pool_flatten(self.backbone_eff(dummy)).shape[1]
            d_reg = adaptive_pool_flatten(self.backbone_regnet(dummy)).shape[1]
            d_mob = adaptive_pool_flatten(self.backbone_mob(dummy)).shape[1]
            d_sep = adaptive_pool_flatten(self.sep_cnn(dummy)).shape[1]

        total_dim = d_eff + d_reg + d_mob + d_sep
        # Small MLP head with dropout
        self.head = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        ).to(self.device)
        self.train()

    def _init_new_params(self):
        for m in self.sep_cnn.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x):
        if x.dim() == 4:
            return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D, got {tuple(x.shape)}")

    def forward(self, x):
        x = self._norm4d(x).to(self.device)

        f_eff = adaptive_pool_flatten(self.backbone_eff(x))
        f_reg = adaptive_pool_flatten(self.backbone_regnet(x))
        f_mob = adaptive_pool_flatten(self.backbone_mob(x))
        f_sep = adaptive_pool_flatten(self.sep_cnn(x))

        fused = torch.cat([f_eff, f_reg, f_mob, f_sep], dim=1)
        return self.head(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self._init_new_params()

        # Per-part learning rates
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])

        backbone_params = list(self.backbone_eff.parameters()) + \
                          list(self.backbone_regnet.parameters()) + \
                          list(self.backbone_mob.parameters())
        new_params = list(self.sep_cnn.parameters()) + list(self.head.parameters())

        param_groups = [
            {'params': backbone_params, 'lr': lr * 0.1},
            {'params': new_params, 'lr': lr},
        ]

        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=momentum,
            weight_decay=1e-4,
        )
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)

        # Count total batches for cosine schedule
        total_batches = len(train_data) if hasattr(train_data, '__len__') else 500

        # Cosine LR schedule
        def cosine_lr(step, total, base_lrs):
            import math
            progress = step / max(total - 1, 1)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))
            return [base_lr * lr_scale for base_lr in base_lrs]

        base_lrs = [g['lr'] for g in self.optimizer.param_groups]

        # Label smoothing loss
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                # Update LR
                cur_lrs = cosine_lr(batch_idx, total_batches, base_lrs)
                for g, lr_val in zip(self.optimizer.param_groups, cur_lrs):
                    g['lr'] = lr_val

                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)

                with autocast("cuda", enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = self.criterion(outputs, labels)

                if not torch.isfinite(loss):
                    continue

                if self.use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                    self.optimizer.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()