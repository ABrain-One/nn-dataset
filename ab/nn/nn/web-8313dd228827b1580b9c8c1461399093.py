import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def supported_hyperparameters():
    return {'lr', 'momentum'}

class GELU(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return F.gelu(x)

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        # x: [B, C, H, W]
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma.view(1, -1, 1, 1) * x + self.beta.view(1, -1, 1, 1)

class AttentionBlock(nn.Module):
    """
    Efficient attention using depthwise convolutions for Q, K, V to reduce parameter count.
    Uses global average pooling for K and V to create a global context vector, 
    then projects it back to spatial dimensions. This is a "Global Context Attention" 
    that is cheaper than full spatial attention.
    """
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        
        # Depthwise conv for Q to preserve spatial structure
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        
        # Global pooling for K and V to create context
        self.k_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
            nn.Linear(dim, dim, bias=False)
        )
        self.v_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
            nn.Linear(dim, dim, bias=False)
        )
        
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        
        # Q: [B, C, H, W] -> [B, heads, H*W, head_dim]
        q = self.q_proj(x)
        q = q.view(B, self.heads, self.head_dim, H * W).permute(0, 1, 3, 2)
        
        # K, V: [B, C, 1, 1] -> [B, C] -> [B, heads, 1, head_dim]
        k = self.k_proj(x) # [B, C]
        v = self.v_proj(x) # [B, C]
        
        k = k.view(B, self.heads, self.head_dim, 1).permute(0, 1, 3, 2)
        v = v.view(B, self.heads, self.head_dim, 1).permute(0, 1, 3, 2)
        
        # Attention: [B, heads, H*W, head_dim] @ [B, heads, head_dim, 1] -> [B, heads, H*W, 1]
        q = q / math.sqrt(self.head_dim)
        
        # Use einsum to handle batched matrix multiplication safely
        # q: [B, H, N, D]
        # k: [B, H, 1, D]
        # We want [B, H, N, 1]
        # bmm requires 3D inputs. 
        # Let's reshape to [B*H, N, D] and [B*H, D, 1]
        
        q_reshaped = q.reshape(B * self.heads, H * W, self.head_dim)
        k_reshaped = k.reshape(B * self.heads, 1, self.head_dim)
        
        # k_reshaped is [B*H, 1, D]
        # We need [B*H, D, 1] for bmm(q, k^T)
        attn = torch.bmm(q_reshaped, k_reshaped.transpose(1, 2))
        
        # Reshape back to [B, H, N, 1]
        attn = attn.reshape(B, self.heads, H * W, 1)
        
        attn = F.softmax(attn, dim=-1)
        
        # Context: [B, heads, H*W, head_dim]
        # v is [B, H, 1, D]
        # We need [B, H, N, D]
        # v_reshaped: [B*H, 1, D]
        # attn_reshaped: [B*H, N, 1]
        v_reshaped = v.reshape(B * self.heads, 1, self.head_dim)
        attn_reshaped = attn.reshape(B * self.heads, H * W, 1)
        
        ctx = torch.bmm(attn_reshaped, v_reshaped)
        
        # Reshape back to [B, H, N, D]
        ctx = ctx.reshape(B, self.heads, H * W, self.head_dim)
        
        # Project back
        ctx = ctx.permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.out_proj(ctx)
        
        return self.norm(x + out)

class ConvBlock(nn.Module):
    """
    Standard Conv-BN-GELU block.
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, kernel_size//2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class HybridBlock(nn.Module):
    """
    Combines a ConvBlock with an AttentionBlock in a residual connection.
    """
    def __init__(self, dim):
        super().__init__()
        self.conv_block = ConvBlock(dim, dim)
        self.attn_block = AttentionBlock(dim)

    def forward(self, x):
        # Conv path
        h = self.conv_block(x)
        # Attention path
        h = self.attn_block(h)
        return x + h

class DownsampleBlock(nn.Module):
    """
    Strided Convolution to reduce spatial dimensions and increase channels.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # Channel Progression: 32 -> 64 -> 128 -> 256
        # This avoids the standard 64-128-256-512.
        
        # Stem: Simple conv to get to 32 channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            GELU()
        )
        
        # Stage 1: 32 channels, 32x32
        # 2 Hybrid Blocks
        self.stage1 = nn.Sequential(
            HybridBlock(32),
            HybridBlock(32)
        )
        
        # Downsample to 64 channels, 16x16
        self.down1 = DownsampleBlock(32, 64)
        
        # Stage 2: 64 channels, 16x16
        # 3 Hybrid Blocks
        self.stage2 = nn.Sequential(
            HybridBlock(64),
            HybridBlock(64),
            HybridBlock(64)
        )
        
        # Downsample to 128 channels, 8x8
        self.down2 = DownsampleBlock(64, 128)
        
        # Stage 3: 128 channels, 8x8
        # 3 Hybrid Blocks
        self.stage3 = nn.Sequential(
            HybridBlock(128),
            HybridBlock(128),
            HybridBlock(128)
        )
        
        # Downsample to 256 channels, 4x4
        self.down3 = DownsampleBlock(128, 256)
        
        # Stage 4: 256 channels, 4x4
        # 2 Hybrid Blocks
        self.stage4 = nn.Sequential(
            HybridBlock(256),
            HybridBlock(256)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, n_classes)
        )
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        x = self.down3(x)
        x = self.stage4(x)
        
        x = self.global_pool(x)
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