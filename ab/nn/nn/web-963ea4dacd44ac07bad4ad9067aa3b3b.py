import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

def supported_hyperparameters():
    return {'lr', 'momentum'}

class AttentionBlock(nn.Module):
    """
    Lightweight self-attention block.
    """
    def __init__(self, channels):
        super(AttentionBlock, self).__init__()
        self.key = nn.Conv2d(channels, channels // 8, kernel_size=1, bias=False)
        self.query = nn.Conv2d(channels, channels // 8, kernel_size=1, bias=False)
        self.value = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.size()
        q = self.query(x).view(b, c // 8, -1).permute(0, 2, 1)
        k = self.key(x).view(b, c // 8, -1)
        v = self.value(x).view(b, c, -1)

        attn = torch.bmm(q, k) / (c // 8) ** 0.5
        attn = F.softmax(attn, dim=-1)
        
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(b, c, h, w)
        
        return x + self.gamma * out

class MBConvBlock(nn.Module):
    """
    MobileNetV2-style Inverted Residual Block.
    """
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=4, use_attention=False):
        super(MBConvBlock, self).__init__()
        self.use_attention = use_attention
        
        # Expansion
        expanded_ch = in_ch * expand_ratio
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, expanded_ch, 1, bias=False),
            nn.BatchNorm2d(expanded_ch),
            nn.SiLU(inplace=True)
        )
        
        # Depthwise
        self.depthwise = nn.Sequential(
            nn.Conv2d(expanded_ch, expanded_ch, 3, stride, 1, groups=expanded_ch, bias=False),
            nn.BatchNorm2d(expanded_ch),
            nn.SiLU(inplace=True)
        )
        
        if use_attention:
            self.attention = AttentionBlock(expanded_ch)
        else:
            self.attention = nn.Identity()

        # Projection
        self.project = nn.Sequential(
            nn.Conv2d(expanded_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        
        # Skip connection
        self.skip = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        shortcut = self.skip(x)
        
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.attention(out)
        out = self.project(out)
        
        return out + shortcut

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        n_classes = out_shape[0] if out_shape else 10
        
        # Derive input channels
        in_ch = in_shape[0] if len(in_shape) == 3 else 3
        
        # Architecture:
        # Stem: 3 -> 16
        # Stage 1: 16 -> 24 (stride 2)
        # Stage 2: 24 -> 40 (stride 2)
        # Stage 3: 40 -> 80 (stride 2)
        # Stage 4: 80 -> 160 (stride 2)
        # Head: GAP -> FC
        
        # We use a unique channel progression: 16, 24, 40, 80, 160
        # This avoids the standard 64-128-256-512.
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True)
        )
        
        # Stage 1: 16 -> 24
        self.stage1 = nn.Sequential(
            MBConvBlock(16, 16, stride=1, expand_ratio=4, use_attention=True),
            MBConvBlock(16, 24, stride=2, expand_ratio=4, use_attention=True),
        )
        
        # Stage 2: 24 -> 40
        self.stage2 = nn.Sequential(
            MBConvBlock(24, 24, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(24, 24, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(24, 40, stride=2, expand_ratio=4, use_attention=True),
        )
        
        # Stage 3: 40 -> 80
        self.stage3 = nn.Sequential(
            MBConvBlock(40, 40, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(40, 40, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(40, 40, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(40, 80, stride=2, expand_ratio=4, use_attention=True),
        )
        
        # Stage 4: 80 -> 160
        self.stage4 = nn.Sequential(
            MBConvBlock(80, 80, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(80, 80, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(80, 80, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(80, 80, stride=1, expand_ratio=4, use_attention=False),
            MBConvBlock(80, 160, stride=1, expand_ratio=4, use_attention=True),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(160, n_classes)
        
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