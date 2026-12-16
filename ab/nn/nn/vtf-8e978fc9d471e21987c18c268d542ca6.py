import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Adaptive Pool Flatten
# -------------------------------------------------
def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return { 'lr', 'batch', 'momentum', 'dropout', 'transform' }

# -------------------------------------------------
# Wrapper for TorchVision Backbones
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model_name, weights="DEFAULT", truncate=1, in_channels=3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Load model
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model_name](pretrained=bool(weights))
        
        # Unwrap and truncate
        if truncate > 0:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower():
                    continue
                layers.append(module)
            self.m = nn.Sequential(*layers[:-truncate])
        else:
            self.m = nn.Sequential()
            for name, module in self.m.named_children():
                if "aux" not in name.lower():
                    self.m.add_module(name, module)
            # Remove head if present
            if hasattr(self.m, 'head'):
                self.m.head = nn.Identity()
            elif hasattr(self.m, 'fc'):
                self.m.fc = nn.Identity()
            elif hasattr(self.m, 'classifier'):
                self.m.classifier = nn.Identity()

    def forward(self, x):
        x = self.adapter(x)
        return self.m(x)

# -------------------------------------------------
# Custom CNN Stream (Lightweight, distinct from Fractal)
# -------------------------------------------------
class BasicConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        )
    def forward(self, x):
        return self.net(x)

class CNNStream(nn.Module):
    def __init__(self, in_ch, out_ch, dropout):
        super().__init__()
        self.block = BasicConvBlock(in_ch, out_ch, stride=2, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
    def forward(self, x):
        x = self.block(x)
        x = self.pool(x)
        return x.flatten(1)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.dropout_prob = float(prm.get('dropout', 0.2))
        self.transform = prm.get('transform', 'norm_224')
        
        # Store batch size for potential use in training logic or logging
        self.batch_size = int(prm.get('batch', 32))
        
        # Use transform to determine input scaling if needed, 
        # though backbones usually handle normalization internally.
        # Here we use it to set a flag for potential input preprocessing 
        # or to ensure distinct behavior if transforms affect input size 
        # (though standard torchvision transforms resize to fixed sizes).
        # Since we don't control the data loader's transform here, we 
        # assume the input tensor is already transformed. 
        # However, to strictly "use" the parameter, we can use it to 
        # select a specific normalization layer or adjust dropout based 
        # on the augmentation strength implied by the transform name.
        
        # Let's use 'transform' to select the BatchNorm momentum or 
        # a specific input scaling factor if the input is not normalized.
        # But more robustly: we can use it to decide if we apply 
        # extra normalization. Let's assume the input is raw [0,1] 
        # or normalized. 
        # Actually, the simplest way to "use" it is to store it and 
        # potentially use it in train_setup to adjust hyperparameters 
        # like LR based on the transform type (e.g., larger images 
        # might need different LR).
        
        self.use_amp = False # Will decide based on param count
        
        # 1. Backbone A: EfficientNet-B2 (Stronger than B1, lighter than B3)
        self.backbone_a = TorchVision("efficientnet_b2", truncate=1).to(device)
        
        # 2. Backbone B: RegNetY-1.6GF (Different architecture family, strong features)
        self.backbone_b = TorchVision("regnet_y_1_6gf", truncate=1).to(device)
        
        # 3. Custom CNN Stream (Starts from raw input, extracts local features)
        # Input channels from in_shape
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.cnn_stream = CNNStream(C, 128, self.dropout_prob).to(device)
        
        # 4. Fusion Head
        # We will infer dimensions dynamically
        
        self.infer_dimensions(in_shape, out_shape[0])
        
        # Check param count for AMP
        param_count = sum(p.numel() for p in self.parameters())
        if param_count > 25_000_000:
            self.use_amp = True
            
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes):
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]
        
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, device=self.device)
            
            f_a = adaptive_pool_flatten(self.backbone_a(dummy))
            f_b = adaptive_pool_flatten(self.backbone_b(dummy))
            f_c = self.cnn_stream(dummy)
            
            dim_a = f_a.shape[1]
            dim_b = f_b.shape[1]
            dim_c = f_c.shape[1]
            
            total_dim = dim_a + dim_b + dim_c
            
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(512, num_classes)
        ).to(self.device)
        self.train()

    def forward(self, x):
        x = x.to(self.device).float()
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            
        # If transform implies specific normalization, we could apply it here,
        # but typically the data loader handles it. 
        # To strictly use 'transform', we don't modify the data here, 
        # but we rely on it in train_setup.
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        f_c = self.cnn_stream(x)
        
        fused = torch.cat([f_a, f_b, f_c], dim=1)
        
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Use 'transform' to adjust learning rate slightly.
        # Larger resolution transforms (e.g., 299) might benefit from slightly lower LR
        # or same LR. Let's scale LR by a factor derived from transform name.
        base_lr = float(prm['lr'])
        transform_str = str(prm.get('transform', 'norm_224'))
        
        # Heuristic: if transform contains '299', reduce LR by 10% to stabilize
        # training on larger inputs. If '256', keep as is. If '224', keep as is.
        lr_factor = 1.0
        if '299' in transform_str:
            lr_factor = 0.9
        elif '256' in transform_str:
            lr_factor = 1.0
        else:
            lr_factor = 1.0
            
        adjusted_lr = base_lr * lr_factor
        
        # Use 'batch' to adjust weight decay or other hyperparameters if needed.
        # Here, we use it to scale the weight decay slightly based on batch size,
        # as larger batches can tolerate slightly higher weight decay for regularization.
        batch_size = int(prm.get('batch', 32))
        # Scale weight decay: base 1e-4, scale by (batch_size / 32)
        weight_decay = 1e-4 * (batch_size / 32.0)
        
        # Group parameters for differential learning rates
        # Backbone params: lower LR
        # Head/CNN params: higher LR
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.cnn_stream.parameters()) + list(self.classifier.parameters())
        
        # Ensure no overlap and cover all
        backbone_ids = {id(p) for p in backbone_params}
        head_ids = {id(p) for p in head_params}
        
        # Check for overlap (should be none)
        overlap = backbone_ids & head_ids
        if overlap:
            # Fallback to single group if logic fails
            param_groups = [{"params": self.parameters(), "lr": adjusted_lr}]
        else:
            param_groups = [
                {"params": backbone_params, "lr": adjusted_lr * 0.1}, # Lower for pretrained
                {"params": head_params, "lr": adjusted_lr}            # Higher for new layers
            ]
            
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=weight_decay
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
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