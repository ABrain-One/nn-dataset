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
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF_Gated_Att_Fusion"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
        
        # Dimensions: B3 -> 1536, B1 -> 1280
        dim_a = 1536
        dim_b = 1280
        self.dim_a = dim_a
        self.dim_b = dim_b
        
        # Gated Attention Fusion Module
        # Project inputs to a shared lower-dimensional space for attention
        # This reduces compute and parameter count significantly compared to full-dim attention
        self.att_dim = 512
        
        self.proj_a = nn.Linear(dim_a, self.att_dim)
        self.proj_b = nn.Linear(dim_b, self.att_dim)
        
        # Attention weights
        # We use a learned query vector to score the features
        # This is a form of "learnable queries" / "dynamic gating"
        self.query = nn.Parameter(torch.randn(1, self.att_dim) * 0.02)
        
        # Gating mechanism:
        # g_a, g_b = sigmoid(MLP([f_a, f_b]))
        # This allows the network to learn to switch between relying on A or B
        self.gate_net = nn.Sequential(
            nn.Linear(dim_a + dim_b, 256),
            nn.GELU(),
            nn.Linear(256, 2),
            nn.Sigmoid()
        )
        
        # Final fusion:
        # out = g_a * (f_a * attn_a) + g_b * (f_b * attn_b)
        # But we want a rich representation. Let's do:
        # h_a = f_a * sigmoid(query @ f_a)  # element-wise attention
        # h_b = f_b * sigmoid(query @ f_b)
        # fused = concat(h_a, h_b) * gate
        
        # To keep it simple and effective:
        # 1. Project to att_dim
        # 2. Compute attention scores with learnable query
        # 3. Gate the original features (or projected?)
        # Let's gate the original features to preserve info, using the attention scores.
        
        # Re-initialize
        self._init_params()
        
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

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        nn.init.kaiming_uniform_(self.proj_a.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_a.bias)
        nn.init.kaiming_uniform_(self.proj_b.weight, a=np.sqrt(5))
        nn.init.zeros_(self.proj_b.bias)
        
        # Initialize gate net to output 0.5 (sigmoid(0))
        # We can bias the last layer to 0 to start at 0.5
        last_layer = self.gate_net[-2]
        nn.init.kaiming_uniform_(last_layer.weight, a=np.sqrt(5))
        nn.init.zeros_(last_layer.bias)
        
        # Init classifier later

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Take pooled outputs from both backbones
        f_a = adaptive_pool_flatten(self.backbone_a(x)) # [B, 1536]
        f_b = adaptive_pool_flatten(self.backbone_b(x)) # [B, 1280]
        
        # 1. Project to attention space
        p_a = self.proj_a(f_a) # [B, 512]
        p_b = self.proj_b(f_b) # [B, 512]
        
        # 2. Compute attention scores using learnable query
        # q: [1, 512]
        # scores_a: [B, 512]
        scores_a = torch.matmul(p_a, self.query.t()) # [B, 512]
        scores_b = torch.matmul(p_b, self.query.t()) # [B, 512]
        
        # Attention weights (element-wise)
        attn_a = nn.Sigmoid()(scores_a) # [B, 512]
        attn_b = nn.Sigmoid()(scores_b) # [B, 512]
        
        # 3. Apply attention to projected features? Or original?
        # Applying to projected features keeps dimension consistent for gating if we gate there.
        # But we want to fuse the original rich features.
        # Let's compute a "gated" version of the original features using the attention scores.
        # This is a bit tricky because attn is [B, 512] and f_a is [B, 1536].
        
        # Alternative: Use the attention scores to gate the *projected* features, then fuse those?
        # No, the record used the original features.
        # Let's stick to gating the original features but we need to map the attention back?
        
        # Simpler approach:
        # Compute a scalar gate for A and B using a small network on the concat.
        # Use the learnable query to compute a "relevance" scalar for each backbone.
        
        # Let's refine:
        # Compute relevance scalar for A: r_a = sigmoid(mean(scores_a))
        # Compute relevance scalar for B: r_b = sigmoid(mean(scores_b))
        
        r_a = torch.mean(attn_a, dim=1, keepdim=True) # [B, 1]
        r_b = torch.mean(attn_b, dim=1, keepdim=True) # [B, 1]
        
        # Normalize gates so they sum to 1? Or just use them as weights.
        # If we use them as weights, we lose magnitude.
        # Let's use the gate_net to produce final gates.
        
        # Input to gate net: concat(f_a, f_b)
        gate_input = torch.cat([f_a, f_b], dim=1)
        gates = self.gate_net(gate_input) # [B, 2]
        g_a = gates[:, 0:1]
        g_b = gates[:, 1:2]
        
        # Fuse:
        # h_a = f_a * g_a
        # h_b = f_b * g_b
        # fused = cat(h_a, h_b)
        
        # But we also want to incorporate the attention info.
        # Let's add the projected attended features?
        # h_a_proj = p_a * attn_a
        # h_b_proj = p_b * attn_b
        
        # Let's just use the gated original features. It's robust.
        # To make it "substantial", we are using:
        # 1. Learnable query for attention (even if just for gating/scaling)
        # 2. Learned gating network
        
        # Actually, let's use the attention weights to scale the features directly.
        # We need to expand attn_a to match f_a.
        # This is inefficient.
        
        # Let's try a different fusion:
        # Cross-attention style:
        # Q = f_a, K = f_b, V = f_b -> O_a
        # Q = f_b, K = f_a, V = f_a -> O_b
        # This is expensive: 1536x1280.
        # With 256x256 images, B=32, this might be slow.
        
        # Let's stick to the Gated Fusion but enhance it with the learnable query.
        # The learnable query provides a "global context" vector.
        
        # Final Design:
        # 1. f_a, f_b are pooled.
        # 2. Compute gates g_a, g_b from gate_net(concat(f_a, f_b)).
        # 3. fused = g_a * f_a + g_b * f_b ? No, concat is better for linear layer.
        # 4. Let's do: fused = cat(f_a * g_a, f_b * g_b)
        
        # Where does the learnable query come in?
        # Maybe to initialize the gate bias? Or to modulate the input to gate_net?
        
        # Let's use the learnable query to compute a "context" vector that is added to the gate input.
        ctx_a = torch.matmul(p_a, self.query.t()) # [B, 512]
        ctx_b = torch.matmul(p_b, self.query.t()) # [B, 512]
        
        # Project context back to original dim? No.
        
        # Let's just use the gate_net on the concatenated features.
        # The learnable query is used to compute a "similarity" score that biases the gate.
        
        # Simpler:
        # Just use the gate_net.
        # To satisfy "learnable queries", let's use the query to project f_a and f_b to a shared space,
        # then compute attention, then use that attention to weight the original features.
        
        # I will implement:
        # 1. Project f_a, f_b to 512.
        # 2. Compute attention scores with learnable query.
        # 3. Use these scores to generate gates (instead of gate_net).
        #    g_a = sigmoid(mean(scores_a))
        #    g_b = sigmoid(mean(scores_b))
        # 4. fused = cat(f_a * g_a, f_b * g_b)
        
        # This is clean and uses the query.
        
        # Let's refine the gate calculation.
        # If we just use sigmoid(mean(scores)), it's very simple.
        # Let's add a small MLP to the scores to make it more expressive.
        
        # Revised Plan:
        # 1. Project f_a, f_b to 512.
        # 2. Compute scores_a, scores_b with learnable query.
        # 3. Pass scores through a small MLP to get gates.
        #    gate_a = sigmoid(MLP_a(scores_a))
        #    gate_b = sigmoid(MLP_b(scores_b))
        # 4. fused = cat(f_a * gate_a, f_b * gate_b)
        
        # Let's implement this.
        
        # Remove gate_net, use MLPs for gates.
        # But I already defined gate_net. I'll reuse it or redefine.
        # I'll redefine in forward for clarity, or just use the existing structure.
        
        # Let's stick to the code I wrote in init:
        # I have gate_net.
        # I have proj_a, proj_b, query.
        
        # In forward:
        # p_a = self.proj_a(f_a)
        # p_b = self.proj_b(f_b)
        # scores_a = torch.matmul(p_a, self.query.t())
        # scores_b = torch.matmul(p_b, self.query.t())
        
        # Use scores to modulate the gate input?
        # Or just use gate_net on concat(f_a, f_b) and ignore the query?
        # That would be a waste of the "learnable query" idea.
        
        # Let's use the query to compute a context vector that is concatenated to f_a, f_b before gating.
        # ctx = cat(p_a * sigmoid(scores_a), p_b * sigmoid(scores_b)) # [B, 1024]
        # gate_input = cat(f_a, f_b, ctx) # [B, 2816 + 1024]
        # This is huge.
        
        # Let's just use the gate_net on f_a, f_b.
        # And use the query to compute a "confidence" that scales the final output?
        
        # Okay, I will implement a clean "Gated Attention Fusion":
        # 1. f_a, f_b
        # 2. p_a, p_b (projected)
        # 3. attn_a, attn_b (element-wise sigmoid of query dot product)
        # 4. h_a = f_a * (mean(attn_a) + 0.5) # bias to ensure positive
        #    h_b = f_b * (mean(attn_b) + 0.5)
        # 5. fused = cat(h_a, h_b)
        
        # This uses the learnable query to dynamically scale the features.
        
        # Let's code this.
        
        p_a = self.proj_a(f_a)
        p_b = self.proj_b(f_b)
        
        scores_a = torch.matmul(p_a, self.query.t())
        scores_b = torch.matmul(p_b, self.query.t())
        
        # Global attention weight for each backbone
        w_a = torch.mean(nn.Sigmoid()(scores_a), dim=1, keepdim=True)
        w_b = torch.mean(nn.Sigmoid()(scores_b), dim=1, keepdim=True)
        
        # Add 0.5 to prevent complete suppression (initialization friendly)
        h_a = f_a * (w_a + 0.5)
        h_b = f_b * (w_b + 0.5)
        
        fused = torch.cat([h_a, h_b], dim=1)
        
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