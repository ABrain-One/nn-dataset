import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
import gc

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = out_shape[0]
        self.dropout_prob = float(prm.get('dropout', 0.1))
        
        # Architecture: Multi-scale Feature Fusion with Attention
        # Stream 1: ResNet18 (Strong local features, ~11.7M params)
        # Stream 2: EfficientNet-B0 (Strong hierarchical features, ~5.3M params)
        # Stream 3: Custom Lightweight Transformer (Global context, ~1M params)
        # Head: Attention-based Fusion + Classifier
        
        # 1. ResNet18
        self.resnet = torchvision.models.resnet18(weights="DEFAULT")
        self.resnet.fc = nn.Identity()
        resnet_dim = 512
        
        # 2. EfficientNet-B0
        self.effnet = torchvision.models.efficientnet_b0(weights="DEFAULT")
        self.effnet.classifier = nn.Identity()
        effnet_dim = 1280
        
        # 3. Lightweight Transformer Stream
        # Input: Global Avg Pooled features from a simple CNN
        self.light_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Simple Transformer Encoder for the light stream
        d_model = 128
        nhead = 4
        self.pos_encoding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=self.dropout_prob, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Fusion Module: Attention based
        # Total input dim: 512 (ResNet) + 1280 (EffNet) + 128 (Transformer) = 1920
        total_dim = resnet_dim + effnet_dim + d_model
        
        # To keep params low, we project to a smaller fusion dimension
        fusion_dim = 512
        
        self.fusion_proj = nn.Sequential(
            nn.Linear(total_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU()
        )
        
        self.fusion_attn = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=8, dropout=self.dropout_prob, batch_first=True)
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.fusion_ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(fusion_dim * 2, fusion_dim)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout_prob),
            nn.Linear(fusion_dim, self.num_classes)
        )
        
        # Initialize
        self._init_weights()

    def _init_weights(self):
        # Initialize the custom parts
        for p in self.light_cnn.parameters():
            if p.dim() > 1:
                nn.init.kaiming_normal_(p, nonlinearity='relu')
        
        nn.init.normal_(self.pos_encoding, mean=0, std=0.02)
        nn.init.xavier_uniform_(self.fusion_attn.in_proj_weight)
        nn.init.zeros_(self.fusion_attn.in_proj_bias)
        
        # Classifier init
        nn.init.kaiming_uniform_(self.classifier[1].weight, a=math.sqrt(5))
        nn.init.zeros_(self.classifier[1].bias)
        
        # Fusion init
        nn.init.xavier_uniform_(self.fusion_proj[0].weight)
        nn.init.zeros_(self.fusion_proj[0].bias)
        nn.init.xavier_uniform_(self.fusion_ffn[0].weight)
        nn.init.zeros_(self.fusion_ffn[0].bias)
        nn.init.xavier_uniform_(self.fusion_ffn[3].weight)
        nn.init.zeros_(self.fusion_ffn[3].bias)

    def forward(self, x):
        # x: (B, C, H, W)
        
        # Stream 1: ResNet
        # ResNet expects (B, C, H, W). Output is (B, 512)
        f_resnet = self.resnet(x)
        
        # Stream 2: EfficientNet
        # EfficientNet expects (B, C, H, W). Output is (B, 1280)
        f_effnet = self.effnet(x)
        
        # Stream 3: Light CNN + Transformer
        f_light = self.light_cnn(x) # (B, 128, 1, 1)
        f_light = f_light.flatten(1) # (B, 128)
        f_light = f_light.unsqueeze(1) # (B, 1, 128)
        f_light = f_light + self.pos_encoding
        f_light = self.transformer(f_light)
        f_light = f_light.squeeze(1) # (B, 128)
        
        # Fusion
        # Concatenate: (B, 1920)
        fused = torch.cat([f_resnet, f_effnet, f_light], dim=1)
        
        # Project to fusion_dim
        fused_proj = self.fusion_proj(fused)
        
        # Attention Fusion
        # MultiheadAttention expects (B, L, E) where L is sequence length.
        # Here we treat the fused vector as a single token (L=1).
        fused_attn, _ = self.fusion_attn(fused_proj.unsqueeze(1), fused_proj.unsqueeze(1), fused_proj.unsqueeze(1))
        fused_attn = fused_attn.squeeze(1)
        
        # FFN
        fused_ffn = self.fusion_ffn(fused_attn)
        fused_out = self.fusion_norm(fused_attn + fused_ffn)
        
        # Classification
        logits = self.classifier(fused_out)
        return logits

    def train_setup(self, prm):
        self.prm = prm
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        lr = float(prm['lr'])
        momentum = float(prm['momentum'])
        
        # Group parameters for differential learning rates
        # 1. Pretrained Backbones (ResNet, EffNet): Low LR
        backbone_params = list(self.resnet.parameters()) + list(self.effnet.parameters())
        
        # 2. Custom Layers (Light CNN, Transformer, Fusion, Classifier): High LR
        custom_params = list(self.light_cnn.parameters()) + \
                         list(self.transformer.parameters()) + \
                         list(self.fusion_proj.parameters()) + \
                         list(self.fusion_attn.parameters()) + \
                         list(self.fusion_norm.parameters()) + \
                         list(self.fusion_ffn.parameters()) + \
                         list(self.classifier.parameters()) + \
                         [self.pos_encoding]
        
        # Remove duplicates just in case
        backbone_ids = set(id(p) for p in backbone_params)
        custom_params = [p for p in custom_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': lr * 0.1},
            {'params': custom_params, 'lr': lr}
        ]
        
        self.optimizer = torch.optim.SGD(param_groups, momentum=momentum, weight_decay=1e-4)
        
        # Estimate steps
        batch_size = int(prm.get('batch', 64))
        # CIFAR-10 train size is 50,000
        total_steps = max(1, 50000 // batch_size)
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=total_steps, eta_min=1e-5)

    def learn(self, train_data):
        self.train()
        
        for inputs, labels in train_data:
            inputs = inputs.to(self.device).float()
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
        gc.collect()

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout', 'batch'}