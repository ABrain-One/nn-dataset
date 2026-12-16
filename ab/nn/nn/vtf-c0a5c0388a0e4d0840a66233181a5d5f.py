import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import gc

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
# Core Components
# -------------------------------------------------

class ChannelSEBlock(nn.Module):
    """
    Squeeze-and-Excitation block for channel recalibration.
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        z = x.mean(dim=(2, 3))  # (B, C)
        z = torch.relu(self.fc1(z))
        z = torch.sigmoid(self.fc2(z))
        return x * z.view(b, c, 1, 1)


class GatedMultiScaleFusion(nn.Module):
    """
    Fuses multi-scale features using a learned gating mechanism.
    Instead of simple averaging, it learns a scalar weight for each scale
    and applies channel-wise SE attention.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.num_inputs = len(input_dims)
        self.input_dims = input_dims
        
        # Project each input feature map to a common channel dimension
        self.projectors = nn.ModuleList()
        self.se_blocks = nn.ModuleList()
        
        for dim in input_dims:
            self.projectors.append(nn.Conv2d(dim, out_dim, kernel_size=1, bias=False))
            self.se_blocks.append(ChannelSEBlock(out_dim))
        
        # Learnable gating weights for each scale
        # Initialize to equal weights (1/num_inputs)
        self.gate_weights = nn.Parameter(torch.ones(self.num_inputs) / self.num_inputs)
        
        # Fusion head
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors, each (B, C_i, H_i, W_i)
        """
        if not feature_maps:
            raise ValueError("No feature maps provided")
            
        B = feature_maps[0].shape[0]
        # Use the resolution of the first map as the target
        H = feature_maps[0].shape[2]
        W = feature_maps[0].shape[3]
        
        processed_maps = []
        for i, fm in enumerate(feature_maps):
            # Resize to common spatial dimensions
            if fm.shape[2] != H or fm.shape[3] != W:
                fm = F.interpolate(fm, size=(H, W), mode='bilinear', align_corners=False)
            
            # Project to common channels
            proj = self.projectors[i](fm)
            
            # Apply SE attention
            attended = self.se_blocks[i](proj)
            
            processed_maps.append(attended)
        
        # Global Average Pooling each map to get vectors
        # (B, out_dim, H, W) -> (B, out_dim)
        pooled_maps = [F.adaptive_avg_pool2d(m, (1, 1)).flatten(1) for m in processed_maps]
        
        # Stack to (B, N, out_dim)
        stacked = torch.stack(pooled_maps, dim=1)
        
        # Compute gating weights
        # Softmax over the gate weights to ensure they sum to 1
        gates = F.softmax(self.gate_weights, dim=0)  # (N,)
        
        # Weighted sum: (B, N, out_dim) * (N,) -> (B, out_dim)
        fused = (stacked * gates.unsqueeze(0).unsqueeze(2)).sum(dim=1)
        
        return self.head(fused)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        num_classes = out_shape[0]

        # --- Backbones ---
        # We use EfficientNet B3 as the primary backbone.
        # We extract features from multiple stages to build a gated multi-scale fusion.
        
        # Load EfficientNet B3
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        # Remove the head (classifier)
        # EfficientNet B3 structure:
        # self.features: Sequential
        # self.avgpool: AdaptiveAvgPool2d
        # self.classifier: Sequential
        # We keep features and avgpool? No, we want raw spatial features from stages.
        # So we only keep self.features.
        self.backbone = nn.Sequential(self.backbone.features)
        
        # Infer dimensions dynamically
        self.infer_dimensions_dynamically(in_shape, num_classes, dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            # Determine input channels and size
            if len(in_shape) == 4:
                C, H, W = in_shape[1], in_shape[2], in_shape[3]
            elif len(in_shape) == 3:
                C, H, W = in_shape[0], in_shape[1], in_shape[2]
            else:
                C, H, W = 3, 224, 224
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            
            # Extract features from specific stages of EfficientNet B3
            # EfficientNet B3 features structure (approximate indices in the Sequential):
            # 0: Conv2d (Stem)
            # 1-4: MBConv (Stage 1)
            # 5-8: MBConv (Stage 2)
            # 9-15: MBConv (Stage 3)
            # 16-22: MBConv (Stage 4)
            # 23: Conv2d (Final projection)
            
            # We capture after the end of each stage.
            # Stage 1 ends at index 4
            # Stage 2 ends at index 8
            # Stage 3 ends at index 15
            # Stage 4 ends at index 22
            # We also capture the final output (index 23) for the deepest features.
            
            target_indices = [4, 8, 15, 22, 23]
            
            stage_features = []
            x = dummy
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in target_indices:
                    stage_features.append(x)
            
            if not stage_features:
                stage_features = [x]
            
            dims = [f.shape[1] for f in stage_features]
            
            # Build Fusion Head
            # Common output dimension for the fusion
            out_dim = 512
            
            self.fusion_head = GatedMultiScaleFusion(
                input_dims=dims,
                out_dim=out_dim,
                num_classes=num_classes,
                dropout_prob=dropout_prob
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
        
        # Extract multi-scale features
        stage_features = []
        h = x
        target_indices = [4, 8, 15, 22, 23]
        
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in target_indices:
                stage_features.append(h)
        
        if not stage_features:
            stage_features = [h]
            
        if is_probing:
            return F.adaptive_avg_pool2d(stage_features[-1], (1, 1)).flatten(1)
        
        return self.fusion_head(stage_features)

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