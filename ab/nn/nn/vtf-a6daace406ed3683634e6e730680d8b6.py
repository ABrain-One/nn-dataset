import torch
import torch.nn as nn
import numpy as np
import gc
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
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Cross-Stream Attention Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "CrossStream_Attention_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.stored_dropout = dropout_prob

        # --- Backbones ---
        # Backbone A: EfficientNet B3 (Strong global/semantic features)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        
        # Backbone B: RegNetY 400MF (Different inductive bias, local/texture features)
        self.backbone_b = TorchVision("regnet_y_400mf", in_channels=3).to(device)

        # --- Fusion Head ---
        # We probe dimensions to build the fusion head dynamically.
        # The head consists of:
        # 1. Spatial Alignment (Interpolate B to match A's spatial size if needed, or just pool)
        # 2. Cross-Stream Attention (Query from A, Key/Value from B)
        # 3. Classifier
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dropout_prob = self.stored_dropout

        with torch.no_grad():
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            out_a = self.backbone_a(dummy)
            # EfficientNet B3 with truncate=1 (removes head) usually outputs 4D features (B, 1536, 7, 7)
            # We flatten this to get global features
            dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            if out_b.dim() == 2:
                out_b = out_b.unsqueeze(-1).unsqueeze(-1)
            
            # Align B to 14x14 (standard mid-level feature size)
            if out_b.shape[-1] != 14:
                out_b = torch.nn.functional.interpolate(out_b, size=(14, 14), mode='nearest')
            
            dim_b_spatial = out_b.shape[1]
            h_b, w_b = out_b.shape[2], out_b.shape[3]
            
            # Build Fusion Head
            # 1. Project B spatial features to a common channel dim (e.g., 128)
            self.b_adapter = nn.Conv2d(dim_b_spatial, 128, kernel_size=1, bias=False)
            
            # 2. Lightweight CNN on B features to extract local patterns
            #    Input: (B, 128, 14, 14)
            #    Output: (B, 128, 14, 14)
            self.b_refiner = nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Dropout2d(p=dropout_prob)
            )
            
            # 3. Cross-Stream Attention
            # Query: f_a (B, dim_a)
            # Key/Value: b_refiner output (B, 128, 14, 14) -> Flatten to (B, 14*14, 128)
            # We project Q, K, V to a common dimension (e.g., 64) for efficiency
            attn_dim = 64
            self.q_proj = nn.Linear(dim_a, attn_dim)
            self.k_proj = nn.Linear(128, attn_dim)
            self.v_proj = nn.Linear(128, attn_dim)
            
            # 4. Classifier
            # Fused output is f_a + attention_output (projected back to dim_a)
            total_dim = dim_a
            self.context_proj = nn.Linear(attn_dim, total_dim)
            self.classifier = nn.Linear(total_dim, num_classes)
            
            # Initialize new params
            for m in [self.b_adapter, self.b_refiner, self.q_proj, self.k_proj, self.v_proj, self.context_proj, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
            # Initialize classifier bias to zero
            nn.init.zeros_(self.classifier.bias)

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
        
        # 1. Global features from Backbone A
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        # 2. Local/Multi-scale features from Backbone B
        x_b = self.backbone_b(x)
        if x_b.dim() == 2:
            x_b = x_b.unsqueeze(-1).unsqueeze(-1)
        
        # Align spatial size to 14x14
        if x_b.shape[-1] != 14:
            x_b = torch.nn.functional.interpolate(x_b, size=(14, 14), mode='nearest')
            
        # Process B features
        x_b = self.b_adapter(x_b)
        x_b = self.b_refiner(x_b)
        
        # Reshape B features for attention: (B, 128, 14, 14) -> (B, 14*14, 128)
        b_feat = x_b.flatten(2).transpose(1, 2)
        
        # 3. Cross-Stream Attention
        # Q: (B, dim_a) -> (B, attn_dim)
        q = self.q_proj(f_a)
        
        # K, V: (B, 14*14, 128) -> (B, 14*14, attn_dim)
        k = self.k_proj(b_feat)
        v = self.v_proj(b_feat)
        
        # Attention scores: (B, attn_dim) @ (B, attn_dim, 14*14) -> (B, 14*14)
        attn_scores = torch.bmm(q.unsqueeze(1), k.transpose(1, 2)) / (q.shape[-1] ** 0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        
        # Context: (B, 14*14) @ (B, 14*14, attn_dim) -> (B, attn_dim)
        context = torch.bmm(attn_weights, v).squeeze(1)
        
        # Project context back to dim_a for residual addition
        context = self.context_proj(context)
        
        # Fuse: f_a + context (residual connection)
        fused = f_a + context
        
        if is_probing: return fused
        return self.classifier(fused)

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