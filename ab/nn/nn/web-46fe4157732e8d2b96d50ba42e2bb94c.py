import torch
import torch.nn as nn
import torch.nn.functional as F

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GELU(nn.Module):
    def __init__(self):
        super(GELU, self).__init__()

    def forward(self, x):
        return F.gelu(x)

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-5):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = x.var(1, keepdim=True, unbiased=False)
        n = (x - u) / torch.sqrt(s + self.eps)
        return n * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)

class GhostModule(nn.Module):
    def __init__(self, in_channels, out_channels, ratio=2):
        super(GhostModule, self).__init__()
        self.ghost_bottleneck = nn.Conv2d(in_channels, out_channels // ratio, 1, bias=False)
        self.ghost_conv = nn.Conv2d(out_channels // ratio, out_channels, 1, bias=False)

    def forward(self, x):
        x = self.ghost_bottleneck(x)
        x = self.ghost_conv(x)
        return x

class GhostConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ratio=2):
        super(GhostConvBlock, self).__init__()
        self.norm1 = LayerNorm2d(in_channels)
        self.ghost = GhostModule(in_channels, out_channels, ratio)
        self.norm2 = LayerNorm2d(out_channels)
        self.act = GELU()

    def forward(self, x):
        y = self.norm1(x)
        y = self.ghost(y)
        y = self.norm2(y)
        y = self.act(y)
        if x.shape[1] != y.shape[1]:
            x = nn.functional.interpolate(x, size=y.shape[2:], mode='bilinear', align_corners=False)
            x = nn.functional.pad(x, (0, y.shape[1] - x.shape[1]))
        return x + y

class AttentionBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super(AttentionBlock, self).__init__()
        self.norm = LayerNorm2d(dim)
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

    def forward(self, x):
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        qkv = qkv.reshape(b, 3, self.heads, c // self.heads, h * w)
        qkv = qkv.permute(1, 0, 2, 3, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(b, c, h, w)
        out = self.proj(out)
        return x + out

class GhostVGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ratio=2):
        super(GhostVGGBlock, self).__init__()
        self.block1 = GhostConvBlock(in_channels, out_channels, ratio)
        self.block2 = GhostConvBlock(out_channels, out_channels, ratio)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        # Architecture:
        # Stem: 3 -> 48 (Conv 7x7 stride 2)
        # Stage 1: 48 channels, 32x32 (2 GhostVGGBlocks)
        # Stage 2: 96 channels, 16x16 (2 GhostVGGBlocks + Attention)
        # Stage 3: 192 channels, 8x8 (2 GhostVGGBlocks + Attention)
        # Stage 4: 384 channels, 4x4 (1 GhostVGGBlock + Attention)
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 48, kernel_size=7, stride=2, padding=3, bias=False),
            LayerNorm2d(48),
            GELU()
        )
        
        # Stage 1
        self.stage1 = nn.Sequential(
            GhostVGGBlock(48, 48, ratio=2),
            GhostVGGBlock(48, 48, ratio=2)
        )
        
        # Transition 1: 48 -> 96, 32 -> 16
        self.trans1 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(96),
            GELU()
        )
        
        # Stage 2
        self.stage2 = nn.Sequential(
            GhostVGGBlock(96, 96, ratio=2),
            GhostVGGBlock(96, 96, ratio=2),
            AttentionBlock(96, heads=4)
        )
        
        # Transition 2: 96 -> 192, 16 -> 8
        self.trans2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(192),
            GELU()
        )
        
        # Stage 3
        self.stage3 = nn.Sequential(
            GhostVGGBlock(192, 192, ratio=2),
            GhostVGGBlock(192, 192, ratio=2),
            AttentionBlock(192, heads=4)
        )
        
        # Transition 3: 192 -> 384, 8 -> 4
        self.trans3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(384),
            GELU()
        )
        
        # Stage 4
        self.stage4 = nn.Sequential(
            GhostVGGBlock(384, 384, ratio=2),
            AttentionBlock(384, heads=4)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, n_classes)
        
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