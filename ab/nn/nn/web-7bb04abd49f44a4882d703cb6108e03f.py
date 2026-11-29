import torch
import torch.nn as nn
import torch.nn.functional as F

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

class GatedInvertedBlock(nn.Module):
    """
    A MobileNetV3-style Inverted Residual Block with a Sigmoid Gating mechanism.
    Structure: Expand (1x1) -> Depthwise (3x3) -> Squeeze-Excite -> Project (1x1)
    The gating is applied to the output of the depthwise conv before projection.
    """
    def __init__(self, in_ch, out_ch, expand_ratio=4, stride=1, se_ratio=4, drop_path_prob=0.0):
        super(GatedInvertedBlock, self).__init__()
        self.use_shortcut = (stride == 1 and in_ch == out_ch)
        
        mid_ch = int(in_ch * expand_ratio)
        
        # Expansion
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        )
        
        # Depthwise
        self.dw = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True)
        )
        
        # Squeeze-Excite (Gating)
        se_ch = max(4, int(mid_ch // se_ratio))
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(mid_ch, se_ch, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(se_ch, mid_ch, bias=False),
            nn.Sigmoid()
        )
        
        # Projection
        self.project = nn.Sequential(
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        shortcut = x
        out = self.expand(x)
        out = self.dw(out)
        
        # Apply Gating
        se_weight = self.se(out)
        # Reshape se_weight to [B, C, 1, 1] to allow broadcasting with [B, C, H, W]
        se_weight = se_weight.view(se_weight.size(0), se_weight.size(1), 1, 1)
        out = out * se_weight
        
        out = self.project(out)
        out = self.drop_path(out)
        
        if self.use_shortcut:
            out = out + shortcut
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Channel progression: 32 -> 64 -> 128 -> 256
        # Reduced block count and head complexity to stay under 5M parameters.
        
        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 32 -> 64, Resolution: H -> H/2
        # 2 blocks: first keeps resolution (32->32), second downsamples (32->64)
        self.stage1 = nn.Sequential(
            GatedInvertedBlock(32, 32, expand_ratio=4, stride=1, drop_path_prob=0.0),
            GatedInvertedBlock(32, 64, expand_ratio=4, stride=2, drop_path_prob=0.0),
        )
        
        # Stage 2: 64 -> 128, Resolution: H/2 -> H/4
        # 2 blocks: 1 keeps resolution (64->64), 1 downsamples (64->128)
        self.stage2 = nn.Sequential(
            GatedInvertedBlock(64, 64, expand_ratio=4, stride=1, drop_path_prob=0.0),
            GatedInvertedBlock(64, 128, expand_ratio=4, stride=2, drop_path_prob=0.0),
        )
        
        # Stage 3: 128 -> 256, Resolution: H/4 -> H/8
        # 2 blocks: 1 keeps resolution (128->128), 1 downsamples (128->256)
        self.stage3 = nn.Sequential(
            GatedInvertedBlock(128, 128, expand_ratio=4, stride=1, drop_path_prob=0.0),
            GatedInvertedBlock(128, 256, expand_ratio=4, stride=2, drop_path_prob=0.0),
        )
        
        # Final Head: 256 -> 256 (Single block for classification refinement)
        # Removed the 512 expansion block to save parameters.
        self.head = nn.Sequential(
            GatedInvertedBlock(256, 256, expand_ratio=4, stride=1, drop_path_prob=0.0)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        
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