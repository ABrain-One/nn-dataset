import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import gc

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = out_shape[0]
        
        # Hyperparameters
        self.dropout = float(prm.get('dropout', 0.1))
        
        # 1. Backbone A: EfficientNet-B0 (Lightweight, strong features)
        # EfficientNet B0 has ~4M params.
        self.backbone_a = torchvision.models.efficientnet_b0(weights="DEFAULT")
        self.backbone_a_features = self.backbone_a.features
        # Output dim is 1280
        self.feat_a_dim = 1280

        # 2. Backbone B: ResNet18 (Lightweight, strong features)
        # ResNet18 has ~11M params.
        self.backbone_b = torchvision.models.resnet18(weights="DEFAULT")
        # We use the feature extractor up to layer4
        # ResNet18 layer4 output is 512 channels
        self.backbone_b_features = nn.Sequential(
            self.backbone_b.conv1,
            self.backbone_b.bn1,
            self.backbone_b.relu,
            self.backbone_b.maxpool,
            self.backbone_b.layer1,
            self.backbone_b.layer2,
            self.backbone_b.layer3,
            self.backbone_b.layer4
        )
        self.feat_b_dim = 512

        # 3. Fusion Module
        # Concatenate features: 1280 + 512 = 1792
        fused_dim = self.feat_a_dim + self.feat_b_dim
        
        # Small MLP to process fused features
        # 1792 -> 1024 -> 512
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_dim, 1024),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(self.dropout)
        )
        
        self.classifier = nn.Linear(512, self.num_classes)

        # Initialize classifier
        nn.init.kaiming_normal_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        # x shape: (B, C, H, W)
        
        # Process with Backbone A (EfficientNet B0)
        feat_a = self.backbone_a_features(x)
        feat_a = F.adaptive_avg_pool2d(feat_a, (1, 1)).flatten(1)
        
        # Process with Backbone B (ResNet18)
        feat_b = self.backbone_b_features(x)
        feat_b = F.adaptive_avg_pool2d(feat_b, (1, 1)).flatten(1)
        
        # Concatenate
        fused = torch.cat([feat_a, feat_b], dim=1)
        
        # MLP
        h = self.fusion_mlp(fused)
        
        # Classification
        out = self.classifier(h)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        
        # Param groups: Backbones (low LR) vs Head (high LR)
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.fusion_mlp.parameters()) + list(self.classifier.parameters())
        
        # Use SGD with momentum
        # Backbones: lr * 0.01
        # Head: lr
        self.param_groups = [
            {'params': backbone_params, 'lr': prm['lr'] * 0.01},
            {'params': head_params, 'lr': prm['lr']}
        ]
        
        self.optimizer = torch.optim.SGD(
            self.param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4
        )
        
        # Cosine Annealing LR Scheduler
        batch_size = prm.get('batch', 64)
        steps_per_epoch = 50000 // batch_size
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=steps_per_epoch,
            eta_min=prm['lr'] * 0.001
        )

    def learn(self, train_data):
        self.train()
        num_batches = len(train_data)
        
        for batch_idx, (inputs, labels) in enumerate(train_data):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            
            # Gradient clipping
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            
            self.optimizer.step()
            
            self.scheduler.step()
            
            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx}/{num_batches}, Loss: {loss.item():.4f}")

def supported_hyperparameters():
    return ['lr', 'momentum', 'dropout', 'batch']