import torch
import torch.nn as nn
import torch.nn.functional as F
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
# Net (Dual-Stream with Gated Bilinear Fusion)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "DualStream_GatedBilinear"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.stored_dropout = dropout_prob

        # --- Backbones ---
        # Backbone A: ResNet18 (Lightweight global/semantic)
        self.backbone_a = TorchVision("resnet18", in_channels=3).to(device)
        
        # Backbone B: EfficientNet B0 (Different inductive bias, local texture)
        self.backbone_b = TorchVision("efficientnet_b0", in_channels=3).to(device)

        # --- Head Initialization ---
        self.fusion_head = None
        self.classifier = None
        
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
            dim_a = adaptive_pool_flatten(out_a).shape[1]
            
            # Probe B
            out_b = self.backbone_b(dummy)
            dim_b = adaptive_pool_flatten(out_b).shape[1]

            # --- Build Fusion Head ---
            # Project to common dimension
            common_dim = 512
            self.proj_a = nn.Linear(dim_a, common_dim, bias=False)
            self.proj_b = nn.Linear(dim_b, common_dim, bias=False)
            
            # Gating Network: Generates gate based on concatenation
            self.gate_net = nn.Sequential(
                nn.Linear(common_dim * 2, common_dim),
                nn.GELU(),
                nn.Dropout(p=dropout_prob),
                nn.Linear(common_dim, common_dim),
                nn.Sigmoid()
            )
            
            # Bilinear Interaction: Element-wise product of gated features
            # This captures second-order interactions (Hadamard product)
            
            # Refine fused features
            self.refiner = nn.Sequential(
                nn.Linear(common_dim * 2, common_dim),
                nn.BatchNorm1d(common_dim),
                nn.GELU(),
                nn.Dropout(p=dropout_prob),
                nn.Linear(common_dim, common_dim)
            )
            
            # Classifier
            self.classifier = nn.Linear(common_dim, num_classes)
            
            # Initialize new params
            for m in [self.proj_a, self.proj_b, self.gate_net, self.refiner, self.classifier]:
                for param in m.parameters():
                    if param.dim() > 1:
                        nn.init.kaiming_uniform_(param, a=np.sqrt(5))
                    else:
                        nn.init.zeros_(param)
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
        
        # 2. Global features from Backbone B
        f_b = adaptive_pool_flatten(self.backbone_b(x))
        
        # 3. Project to common space
        h_a = self.proj_a(f_a)
        h_b = self.proj_b(f_b)
        
        # 4. Gating
        gate_input = torch.cat([h_a, h_b], dim=1)
        gate = self.gate_net(gate_input)
        
        # 5. Gated Bilinear Fusion
        # Apply gate to one stream, then multiply (Hadamard)
        h_a_gated = h_a * gate
        fused = h_a_gated * h_b
        
        # 6. Refine
        # Concatenate original and fused for stability
        # Note: refiner expects common_dim*2 input.
        # We use [h_a, h_b] as the main input to the refiner.
        # The bilinear product 'fused' is added to the refined output.
        
        concat_input = torch.cat([h_a, h_b], dim=1)
        refined = self.refiner(concat_input)
        final_feat = refined + fused
        
        if is_probing: return final_feat
        return self.classifier(final_feat)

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