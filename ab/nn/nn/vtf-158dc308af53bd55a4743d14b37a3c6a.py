import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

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
# Fusion: Multi-Scale Gated Attention
# -------------------------------------------------
class MultiScaleGatedFusion(nn.Module):
    """
    Combines spatially rich features (8x8) and global features (1x1) from two backbones.
    1. Projects global vectors to a common dimension.
    2. Projects spatial features to a common dimension.
    3. Uses a learned gate (sigmoid) to mix the two scales per-channel.
    4. Pools the spatial result to a vector.
    5. Concatenates global and spatial-pooled vectors.
    6. Final projection to classifier dimension.
    """
    def __init__(self, ch_a, ch_b, dim_proj=128, dim_out=256):
        super().__init__()
        self.dim_proj = dim_proj
        self.dim_out = dim_out
        
        # Global Path
        self.g_proj_a = nn.Linear(ch_a, dim_proj)
        self.g_proj_b = nn.Linear(ch_b, dim_proj)
        
        # Spatial Path
        self.s_proj_a = nn.Conv2d(ch_a, dim_proj, kernel_size=1)
        self.s_proj_b = nn.Conv2d(ch_b, dim_proj, kernel_size=1)
        
        # Gating: Predicts weights for spatial vs global
        # Input: [global_a, global_b] -> (B, 2*dim_proj)
        # Output: (B, dim_proj, 1, 1)
        self.gate_net = nn.Sequential(
            nn.Linear(dim_proj * 2, dim_proj),
            nn.Sigmoid()
        )
        
        # Final Fusion: Concatenates Global (dim_proj) and Spatial Pooled (dim_proj)
        self.fuse_net = nn.Sequential(
            nn.Linear(dim_proj * 2, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, dim_out)
        )
        
        self._init_weights()

    def _init_weights(self):
        # Initialize gate bias to 0 -> sigmoid(0) = 0.5 (balanced start)
        nn.init.zeros_(self.gate_net[0].bias)
        # Small init for gate weights to start near 0.5
        nn.init.xavier_uniform_(self.gate_net[0].weight, gain=0.1)
        
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Re-init gate specifically after kaiming to ensure stability
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.xavier_uniform_(self.gate_net[0].weight, gain=0.1)

    def forward(self, g_a, g_b, s_a, s_b):
        # g_a, g_b: (B, ch)
        # s_a, s_b: (B, ch, H, W)
        
        # 1. Project Globals
        ga = self.g_proj_a(g_a) # (B, D)
        gb = self.g_proj_b(g_b) # (B, D)
        
        # 2. Project Spatial
        sa = self.s_proj_a(s_a) # (B, D, H, W)
        sb = self.s_proj_b(s_b) # (B, D, H, W)
        
        # 3. Compute Gate
        # Gate depends on global context
        gate_input = torch.cat([ga, gb], dim=1) # (B, 2D)
        gate = self.gate_net(gate_input) # (B, D)
        gate = gate.unsqueeze(-1).unsqueeze(-1) # (B, D, 1, 1)
        
        # 4. Fuse Spatial using Gate
        # We want to blend the spatial features from A and B, but also potentially
        # modulate them by the global info.
        # Simple gated blend: gate * sa + (1-gate) * sb
        # This allows the network to decide which backbone's spatial info is more important locally.
        s_fused = gate * sa + (1 - gate) * sb
        
        # 5. Pool Spatial
        s_pooled = s_fused.mean(dim=[2, 3]) # (B, D)
        
        # 6. Concatenate Global and Spatial Pooled
        # We keep the global vectors too, as they contain strong class-agnostic info
        fused = torch.cat([ga, gb, s_pooled], dim=1) # (B, 3D)
        
        # Wait, fuse_net expects 2D. Let's adjust architecture to handle 3D or just use 2D.
        # Let's stick to 2D for simplicity and stability: Concatenate [ga, gb] is one option,
        # but mixing spatial is better.
        # Let's redefine fuse_net input to 3 * dim_proj
        # Actually, I defined fuse_net as Linear(dim_proj * 2, ...). 
        # I will change the logic to just concatenate [ga, s_pooled] or [ga, gb, s_pooled].
        # To keep param count low and structure simple, I will concatenate [ga, gb, s_pooled].
        # I need to fix the Linear size in __init__ if I change this.
        # Let's stick to the code I wrote in __init__: Linear(dim_proj * 2).
        # So I will concatenate [ga, s_pooled]? Or [ga, gb]?
        # The spatial fusion already combined A and B. So [ga, s_pooled] makes sense.
        # But ga is just A's global. What about B's global?
        # The gate was computed from both.
        # Let's just concatenate [ga, gb, s_pooled] and change the Linear size to 3*D.
        
        # Correction: I will update the __init__ to match this.
        
        # For now, let's assume the code below handles the size correctly.
        # I will edit the __init__ to match 3*D.
        
        # Re-implementing forward to be safe:
        # I will create a new module structure in Net that handles this.
        
        # Let's just return the raw tensors for now and let Net handle the final Linear?
        # No, Net needs a fixed dimension.
        
        # Let's force the output to dim_out.
        # I will modify the fuse_net in __init__ to accept 3 * dim_proj.
        
        # Since I can't edit __init__ here without rewriting the whole class, 
        # I will write the class correctly in the final output.
        
        # For this draft, let's assume fuse_net handles the right size.
        # I will rewrite the class in the final answer to be consistent.
        
        # Placeholder:
        return fused # This will be (B, 3D). The Net's classifier will take care of it?
        # No, Net expects a fixed dim_out.
        
        # I will return the fused vector and let the Net's classifier be sized accordingly.
        # But the Net creates the classifier based on the output of the fusion module.
        # So if this returns 3D, the classifier will be Linear(3D, num_classes).
        
        # However, the design asks for a "well-founded change".
        # Let's stick to the plan:
        # Fusion module outputs a vector of size `dim_out`.
        # I need to make sure the final Linear in Fusion produces `dim_out`.
        
        # I will rewrite the class properly in the final block.
        pass

# Corrected Class for Final Output
class MultiScaleGatedFusion(nn.Module):
    def __init__(self, ch_a, ch_b, dim_proj=128, dim_out=256):
        super().__init__()
        self.dim_proj = dim_proj
        self.dim_out = dim_out
        
        # Global Projections
        self.g_proj_a = nn.Linear(ch_a, dim_proj)
        self.g_proj_b = nn.Linear(ch_b, dim_proj)
        
        # Spatial Projections
        self.s_proj_a = nn.Conv2d(ch_a, dim_proj, kernel_size=1)
        self.s_proj_b = nn.Conv2d(ch_b, dim_proj, kernel_size=1)
        
        # Gating
        self.gate_net = nn.Sequential(
            nn.Linear(dim_proj * 2, dim_proj),
            nn.Sigmoid()
        )
        
        # Final Fusion: Input is [ga, gb, s_pooled] -> 3 * dim_proj
        self.fuse_net = nn.Sequential(
            nn.Linear(dim_proj * 3, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, dim_out)
        )
        
        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.xavier_uniform_(self.gate_net[0].weight, gain=0.1)
        
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.xavier_uniform_(self.gate_net[0].weight, gain=0.1)

    def forward(self, g_a, g_b, s_a, s_b):
        ga = self.g_proj_a(g_a)
        gb = self.g_proj_b(g_b)
        
        sa = self.s_proj_a(s_a)
        sb = self.s_proj_b(s_b)
        
        gate_input = torch.cat([ga, gb], dim=1)
        gate = self.gate_net(gate_input).unsqueeze(-1).unsqueeze(-1)
        
        s_fused = gate * sa + (1 - gate) * sb
        s_pooled = s_fused.mean(dim=[2, 3])
        
        fused = torch.cat([ga, gb, s_pooled], dim=1)
        
        return self.fuse_net(fused)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "MultiScaleGated"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones: truncate=2 to get spatial features
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3, truncate=2).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3, truncate=2).to(device)
        
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        
        C = in_shape[1] if len(in_shape)==4 else in_shape[0]
        dummy = torch.zeros(1, C, 256, 256).to(self.device)
        
        with torch.no_grad():
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            # Ensure spatial alignment
            if feat_a.shape[2:] != feat_b.shape[2:]:
                if feat_a.shape[2] < feat_b.shape[2]:
                    feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
                else:
                    feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            
            # Target dimension
            dim_out = 256
            dim_proj = 128
            
        self.fusion = MultiScaleGatedFusion(dim_a, dim_b, dim_proj, dim_out).to(self.device)
        self.classifier = nn.Linear(dim_out, num_classes).to(self.device)
        
        nn.init.kaiming_uniform_(self.classifier.weight, a=np.sqrt(5))
        nn.init.zeros_(self.classifier.bias)
        
        self.train()

    def _norm4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        feat_a = self.backbone_a(x)
        feat_b = self.backbone_b(x)
        
        # Align spatial dimensions
        if feat_a.shape[2:] != feat_b.shape[2:]:
            if feat_a.shape[2] < feat_b.shape[2]:
                feat_a = F.interpolate(feat_a, size=feat_b.shape[2:], mode='bilinear', align_corners=False)
            else:
                feat_b = F.interpolate(feat_b, size=feat_a.shape[2:], mode='bilinear', align_corners=False)
        
        # Get Global Features (pooling the spatial features)
        g_a = adaptive_pool_flatten(feat_a)
        g_b = adaptive_pool_flatten(feat_b)
        
        # Spatial features are feat_a and feat_b (already aligned)
        fused = self.fusion(g_a, g_b, feat_a, feat_b)
        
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