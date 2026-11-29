import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes SE (Squeeze-and-Excitation) block for channel attention.
    Uses GELU in the SE gating mechanism.
    """
    def __init__(self, channels, depth, se_reduction=8):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # SE Block with GELU
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // se_reduction)),
            nn.GELU(),
            nn.Linear(max(1, channels // se_reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.branch(x)
        # Apply SE
        b, c, _, _ = out.size()
        y = self.avg_pool(out).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = out * y
        
        out = self.drop_path(out)
        return x + out

class MoEHead(nn.Module):
    """
    Mixture of Experts Head using Gumbel-Softmax gating.
    Replaces the single Global Context Aggregator (GCA) with a sparse MoE structure.
    This allows the head to dynamically select different expert transformations
    based on the input features, leveraging the differentiable Gumbel-Softmax
    trick to maintain gradient flow through the discrete selection process.
    """
    def __init__(self, in_channels, out_channels, num_experts=4, k=2, hidden_dim=256):
        super(MoEHead, self).__init__()
        self.num_experts = num_experts
        self.k = k
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Expert Networks: Each expert is a small MLP
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_channels)
            ) for _ in range(num_experts)
        ])
        
        # Gating Network: Produces logits for each expert
        self.gate = nn.Linear(in_channels, num_experts)
        
        # Temperature for Gumbel-Softmax (starts high, anneals down)
        # We initialize tau=1.0 and decay it during training if needed, 
        # but for simplicity in this module, we use a fixed moderate tau 
        # or rely on the hard=True straight-through estimator which is stable.
        # According to P1/P2, hard=True uses the straight-through trick.
        self.tau = 1.0

    def forward(self, x):
        # x: (B, C)
        # Compute gate logits
        logits = self.gate(x)  # (B, E)
        
        # Sample from Gumbel-Softmax distribution
        # Use hard=True to get one-hot selection but retain gradients from soft version
        # This implements the "Straight-through" estimator described in P1/P2
        y_soft = F.gumbel_softmax(logits, tau=self.tau, hard=False)
        y_hard = F.gumbel_softmax(logits, tau=self.tau, hard=True)
        
        # Straight-through: y = y_hard - y_soft.detach() + y_soft
        # This ensures the output is one-hot (sparse) but gradients flow through y_soft
        gate_weights = y_hard - y_soft.detach() + y_soft
        
        # gate_weights shape: (B, E)
        
        # Apply experts
        # We need to apply each expert to x and then combine based on gate_weights
        # Since we use hard sampling, only top-k experts (actually 1 per sample in standard Gumbel-Softmax hard) 
        # are active. However, Gumbel-Softmax hard returns a one-hot vector.
        # To use top-k, we would need a modified Gumbel-Top-k. 
        # Standard Gumbel-Softmax hard selects 1 expert. 
        # Let's stick to selecting 1 expert per sample for stability, 
        # or we can average the top-k by sorting. 
        # Given the constraint and simplicity, we will compute the weighted sum of all expert outputs,
        # but since y_hard is one-hot, only one expert contributes per sample.
        
        # Compute output of each expert: (B, E, Out)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        
        # Weighted sum: (B, E) @ (B, E, Out) -> (B, Out)
        # gate_weights is (B, E). We need to multiply and sum over E.
        # gate_weights.unsqueeze(2) * expert_outputs -> (B, E, Out)
        # sum over dim=1 -> (B, Out)
        out = torch.sum(gate_weights.unsqueeze(2) * expert_outputs, dim=1)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture Design:
        # Stem: 3 -> 64
        # Stage 1: 64 channels, 32x32 (3 Fractal Res Blocks, depth 3)
        # Stage 2: 128 channels, 16x16 (2 Fractal Res Blocks, depth 2)
        # Stage 3: 256 channels, 8x8 (2 Fractal Res Blocks, depth 2)
        # Stage 4: 512 channels, 4x4 (2 Fractal Res Blocks, depth 1)
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        # Stage 1: 64 channels, 32x32
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        # Transition 1: 64 -> 128, 32x32 -> 16x16
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        # Stage 2: 128 channels, 16x16
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        # Transition 2: 128 -> 256, 16x16 -> 8x8
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        # Stage 3: 256 channels, 8x8
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        # Transition 3: 256 -> 512, 8x8 -> 4x4
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        # Stage 4: 512 channels, 4x4
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        # NEW: Mixture of Experts (MoE) Head
        # Replaces the single Global Context Aggregator (GCA) with a MoE structure.
        # The head takes the globally pooled features (512 dims) and passes them
        # through a set of expert MLPs, selected via Gumbel-Softmax gating.
        # This introduces non-linear, input-dependent routing which can capture
        # diverse feature patterns more effectively than a single fixed MLP.
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.moe_head = MoEHead(
            in_channels=512,
            out_channels=n_classes,
            num_experts=4,
            k=2, # Not strictly used in standard Gumbel-Softmax hard, but indicates intent
            hidden_dim=256
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
        x = self.stage4(x)
        
        # Global Average Pooling
        x = self.pool(x)
        x = x.flatten(1)  # (B, 512)
        
        # MoE Head
        x = self.moe_head(x)
        
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        
        # AdamW with momentum mapped to beta1
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=prm['lr'],
            betas=(prm['momentum'], 0.999),
            weight_decay=1e-4
        )
        
        # Store batch size
        self.batch_size = prm.get('batch', 128)
        
        return self.optimizer

    def learn(self, train_data):
        self.train()
        
        try:
            total_steps = len(train_data)
        except (TypeError, AttributeError):
            total_steps = 1000
        
        # Cosine schedule within 1 epoch
        # Start at lr, end at 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=0.0
        )
        
        for i, (inputs, labels) in enumerate(train_data):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            
            self.optimizer.step()
            scheduler.step()