import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import gc
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Adaptive Pooling
# -------------------------------------------------
def adaptive_pool_flatten(x):
    if x.ndim == 4:
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3:
        return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 4 else x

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
# Architecture Components
# -------------------------------------------------

class ChannelAttention(nn.Module):
    """
    Lightweight SE-style channel attention.
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)
        self.act = nn.ReLU()

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        z = x.mean(dim=(2, 3)) # (B, C)
        a = self.fc1(z)
        a = self.act(a)
        a = self.fc2(a)
        a = torch.sigmoid(a)
        return x * a.view(B, C, 1, 1)

class GatedFusionHead(nn.Module):
    """
    Takes a list of multi-scale feature maps (B, C_i, H_i, W_i).
    1. Projects each to a common dimension D.
    2. Applies channel attention to each.
    3. Global Average Pools each.
    4. Concatenates the pooled vectors.
    5. Applies a gating mechanism (softmax over stages) to learn which scale is most informative.
    6. Projects to num_classes.
    """
    def __init__(self, input_dims, out_dim, num_classes, dropout_prob):
        super().__init__()
        self.input_dims = input_dims
        self.num_stages = len(input_dims)
        
        # Projectors to common dimension
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, out_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_dim)
            ) for dim in input_dims
        ])
        
        # Channel Attention for each stage (after projection)
        self.attentions = nn.ModuleList([
            ChannelAttention(out_dim) for _ in range(self.num_stages)
        ])
        
        # Global Average Pooling (implicit in forward)
        
        # Gating Network: Takes concatenated pooled features (num_stages * out_dim)
        # and outputs a weight for each stage
        self.gate = nn.Sequential(
            nn.Linear(self.num_stages * out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, self.num_stages),
            nn.Softmax(dim=1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dim, num_classes)
        )

    def forward(self, feature_maps):
        """
        feature_maps: List of tensors (B, C_i, H_i, W_i)
        """
        B = feature_maps[0].shape[0]
        pooled_features = []
        
        for i, fm in enumerate(feature_maps):
            # Project
            proj = self.projectors[i](fm)
            # Attention
            att = self.attentions[i](proj)
            # Pool
            pooled = F.adaptive_avg_pool2d(att, (1, 1)).flatten(1) # (B, out_dim)
            pooled_features.append(pooled)
            
        # Concatenate: (B, num_stages * out_dim)
        concat = torch.cat(pooled_features, dim=1)
        
        # Gating: (B, num_stages)
        weights = self.gate(concat)
        
        # Weighted Sum: (B, out_dim)
        # weights: (B, num_stages) -> (B, num_stages, 1)
        weighted_sum = torch.sum(weights.unsqueeze(2) * torch.stack(pooled_features, dim=1), dim=1)
        
        # Classify
        return self.classifier(weighted_sum)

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

        # Load EfficientNet-B3
        # We need to keep the backbone but remove the head.
        # EfficientNet-B3 in torchvision:
        # self.features (Sequential)
        # self.classifier (Linear)
        
        self.backbone = torchvision.models.efficientnet_b3(weights="DEFAULT")
        
        # We will extract features from the end of stages 1, 2, 3, 4, and the final projection.
        # Indices in self.backbone.features:
        # Stage 1 end: index 1
        # Stage 2 end: index 2
        # Stage 3 end: index 3
        # Stage 4 end: index 4
        # Final: index 5
        
        self.extract_indices = [1, 2, 3, 4, 5]
        
        # We need to determine the channel dimensions of these outputs.
        # We will do this dynamically by running a dummy forward pass.
        # However, we must be careful: the backbone is a module.
        # We will wrap the backbone features in a custom module that allows extraction.
        
        self.features_module = self.backbone.features
        
        # Probe dimensions
        self._probe_dimensions(in_shape)
        
        # Build Head
        # out_dim for fusion
        out_dim = 256
        
        self.head = GatedFusionHead(
            input_dims=self.probed_dims,
            out_dim=out_dim,
            num_classes=num_classes,
            dropout_prob=dropout_prob
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def _probe_dimensions(self, in_shape):
        """
        Run a dummy input through the backbone to determine the channel dimensions
        of the tensors at the specified extraction indices.
        """
        self.to(self.device)
        self.eval()
        
        # Determine input shape
        if len(in_shape) == 4:
            C, H, W = in_shape[1], in_shape[2], in_shape[3]
        elif len(in_shape) == 3:
            C, H, W = in_shape[0], in_shape[1], in_shape[2]
        else:
            C, H, W = 3, 224, 224
            
        dummy = torch.zeros(1, C, H, W).to(self.device)
        
        probed_dims = []
        x = dummy
        with torch.no_grad():
            for i, layer in enumerate(self.features_module):
                x = layer(x)
                if i in self.extract_indices:
                    probed_dims.append(x.shape[1])
                    
        self.probed_dims = probed_dims
        self.train()

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        # Normalize input to 4D
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        x = x.to(self.device).float()
        
        # Extract features
        feature_maps = []
        h = x
        for i, layer in enumerate(self.features_module):
            h = layer(h)
            if i in self.extract_indices:
                feature_maps.append(h)
                
        if is_probing:
            # Return a dummy output for probing (e.g., for shape checking)
            return adaptive_pool_flatten(feature_maps[-1])
        
        # Fuse
        return self.head(feature_maps)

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