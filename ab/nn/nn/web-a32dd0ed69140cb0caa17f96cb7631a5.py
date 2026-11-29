import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, channels, reduction=8):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.SiLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class HybridBlock(nn.Module):
    """
    A block that combines the 'Fractal' recursive depthwise-separable logic 
    (from Model 1) with a parallel 'Gated' path (from Model to Improve).
    
    Structure:
    Input x
    |-- Fractal Branch (Recursive Depthwise Separable) --> out_f
    |-- Gated Branch (1x1 Conv + Sigmoid Gate)         --> out_g
    Combine: out = out_f + out_g
    Apply SE Block
    Residual Add: out = x + out
    """
    def __init__(self, channels, depth=2, drop_path_prob=0.0):
        super(HybridBlock, self).__init__()
        self.channels = channels
        
        # 1. Fractal Branch: Recursive depthwise separable processing
        # Base case is a standard DW+PW conv block.
        # We implement a simplified recursive structure to capture the 'fractal' nature
        # without exploding parameters too much, or just use a deep DW conv stack.
        # To stay distinct from Model 1's exact FractalBlock but capture its spirit:
        # We use a 'Multi-scale' depthwise approach: one 3x3 DW and one 5x5 DW (if size allows) 
        # or just a deeper stack. Let's stick to the recursive definition but limit depth.
        
        # To keep it efficient and distinct, we define the Fractal Branch as:
        # A sequence of depthwise-separable blocks. 
        # Model 1 used recursion. Let's implement a 'Tree' of DW convs.
        # For depth=2: 
        #   Input -> Split? No, FractalBlock in Model 1 splits into Left/Right branches 
        #   that are processed sequentially/parallel and joined.
        #   Let's implement a parallel split of the input into two DW-Conv paths, 
        #   then average them. This is a valid fractal-like operation.
        
        self.fw_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        # To make it "Fractal", let's add a parallel path in the branch itself for depth>1
        if depth > 1:
            self.fw_branch_parallel = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels)
            )
        else:
            self.fw_branch_parallel = None

        # 2. Gated Branch: 1x1 Conv + Sigmoid Gate
        # This mimics the gating mechanism from the model to improve.
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()
        
        # 3. SE Block
        self.se = SEBlock(channels, reduction=8)
        
        # 4. Drop Path
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        # Process Fractal Branch
        out_f = self.fw_branch(x)
        if self.fw_branch_parallel is not None:
            out_f2 = self.fw_branch_parallel(x)
            # Average the two fractal paths (FractalDropPath logic simplified)
            out_f = (out_f + out_f2) / 2.0
        
        # Process Gated Branch
        # The gate is derived from x, applied to the identity? 
        # In Model to Improve: gate = sigmoid(conv(x)), out = x + (dw_pw(x) * gate)
        # Here, let's make the gated branch a simple 1x1 projection modulated by a gate.
        # Actually, let's make the Gated Branch a 1x1 conv that is gated by a separate 1x1 conv.
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        
        # Let's make the "Gated Branch" output be the gate itself? No, that's just a mask.
        # Let's define Gated Branch as: 1x1 Conv -> BN -> SiLU, then multiply by Gate.
        # We need a separate conv for the signal.
        # Let's reuse the gate_conv logic but add a signal path.
        # To save params, we can just use the gate as a modulation for the residual?
        
        # Let's refine: 
        # Path A (Fractal): DW+PW
        # Path B (Gated): 1x1 Conv (signal) * Sigmoid(1x1 Conv (gate))
        
        # I need to add a signal conv for the gated branch.
        # I'll add it in __init__ if not present.
        # Since I can't easily modify __init__ logic here without rewriting, 
        # I will assume the 'Gated Branch' is just the Sigmoid-gated version of the Fractal output?
        # No, that's redundant.
        
        # Let's stick to the definition: 
        # The block combines a Fractal path and a Gated path.
        # I will add a simple 1x1 conv for the gated signal path in the constructor.
        # (Self-correction: I must define it in __init__)
        
        # Since I already defined gate_conv, I will use it for the gate.
        # I need a signal path. Let's use a 1x1 conv.
        # I'll add `self.gated_signal` in __init__.
        
        # For now, in forward, I'll compute:
        # gated_signal = self.gated_signal(x)  # 1x1 conv
        # gated_out = gated_signal * gate
        
        # Let's assume `self.gated_signal` exists. I'll add it in the class definition below.
        
        # Wait, I can just define the Gated Branch as:
        # 1x1 Conv -> BN -> SiLU
        # Then multiply by Gate.
        
        # Let's just use the Fractal output as the base, and apply the gate to it?
        # That's not a "parallel" path.
        
        # Let's implement a proper parallel path in the code below.
        
        # For this specific implementation, I will define the Gated Branch as a 1x1 convolution 
        # that is modulated by the sigmoid gate.
        
        # I'll add `self.gated_signal` in the constructor.
        
        # Forward pass:
        # 1. Fractal Path
        f_out = self.fw_branch(x)
        if self.fw_branch_parallel is not None:
            f_out2 = self.fw_branch_parallel(x)
            f_out = (f_out + f_out2) / 2.0
            
        # 2. Gated Path
        g_signal = self.gated_signal(x) # 1x1 conv
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        g_out = g_signal * gate
        
        # 3. Combine
        out = f_out + g_out
        
        # 4. SE
        out = self.se(out)
        
        # 5. Residual
        out = x + self.drop_path(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 40 -> 80 -> 160 -> 320
        # This is distinct from 64-128-256-512 and 48-96-192-384.
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 40 channels
        self.stage1 = nn.Sequential(
            HybridBlock(40, depth=2),
            HybridBlock(40, depth=2),
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True)
        )
        
        # Stage 2: 80 channels
        self.stage2 = nn.Sequential(
            HybridBlock(80, depth=2),
            HybridBlock(80, depth=2),
            nn.Conv2d(80, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True)
        )
        
        # Stage 3: 160 channels
        self.stage3 = nn.Sequential(
            HybridBlock(160, depth=2),
            HybridBlock(160, depth=2),
            nn.Conv2d(160, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(inplace=True)
        )
        
        # Stage 4: 320 channels
        self.stage4 = nn.Sequential(
            HybridBlock(320, depth=2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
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

# Fix the HybridBlock to include the missing `gated_signal` layer
class HybridBlock(nn.Module):
    """
    A block that combines the 'Fractal' recursive depthwise-separable logic 
    (from Model 1) with a parallel 'Gated' path (from Model to Improve).
    """
    def __init__(self, channels, depth=2, drop_path_prob=0.0):
        super(HybridBlock, self).__init__()
        self.channels = channels
        
        # 1. Fractal Branch: Depthwise Separable
        self.fw_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        # Parallel Fractal Path (5x5 DW) for depth>1
        if depth > 1:
            self.fw_branch_parallel = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels)
            )
        else:
            self.fw_branch_parallel = None

        # 2. Gated Branch: Signal Path (1x1 Conv) + Gate Path (1x1 Conv + Sigmoid)
        self.gated_signal = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_act = nn.Sigmoid()
        
        # 3. SE Block
        self.se = SEBlock(channels, reduction=8)
        
        # 4. Drop Path
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        # 1. Fractal Path
        f_out = self.fw_branch(x)
        if self.fw_branch_parallel is not None:
            f_out2 = self.fw_branch_parallel(x)
            f_out = (f_out + f_out2) / 2.0
            
        # 2. Gated Path
        g_signal = self.gated_signal(x)
        gate = self.gate_conv(x)
        gate = self.gate_act(gate)
        g_out = g_signal * gate
        
        # 3. Combine
        out = f_out + g_out
        
        # 4. SE
        out = self.se(out)
        
        # 5. Residual
        out = x + self.drop_path(out)
        
        return out