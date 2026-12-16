import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import gc

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout', 'mixup_alpha', 'label_smoothing', 'freeze_epochs', 'head_lr_mult', 'weight_decay'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_shape = in_shape
        self.num_classes = out_shape[0]
        
        # Hyperparameters
        self.dropout_p = float(prm.get('dropout', 0.1))
        self.mixup_alpha = float(prm.get('mixup_alpha', 0.4))
        self.label_smoothing = float(prm.get('label_smoothing', 0.1))
        self.freeze_epochs = float(prm.get('freeze_epochs', 0.0)) # We do 1 epoch, so this is effectively 0 or a fraction
        self.head_lr_mult = float(prm.get('head_lr_mult', 10.0))
        self.weight_decay = float(prm.get('weight_decay', 1e-4))
        
        # Determine input channels
        if len(in_shape) == 4:
            self.in_channels = in_shape[1]
            self.in_h = in_shape[2]
            self.in_w = in_shape[3]
        else:
            self.in_channels = in_shape[0]
            self.in_h = in_shape[1]
            self.in_w = in_shape[2]

        # Backbone: ResNet-50 (ImageNet pretrained)
        # We will use the features up to the average pooling.
        # ResNet50 features: 2048
        base_model = torchvision.models.resnet50(weights="DEFAULT")
        
        # Extract features
        self.backbone = nn.Sequential(*list(base_model.children())[:-1])
        
        # Freeze the backbone initially? The prompt says "fine-tuned... for exactly one epoch".
        # To be different from the "similar" model (which likely used EfficientNet/RegNet),
        # let's use a ResNet50 but with a specific fusion strategy: 
        # We will use a "Bottleneck" fusion that projects the features to a smaller space 
        # and then uses a small MLP.
        
        # To make it distinct:
        # 1. Use ResNet50.
        # 2. Add a "Spatial Attention" module (SE-like) before the head.
        # 3. Use a specific training recipe: Mixup + Label Smoothing.
        
        # SE Module for the 2048-dim features
        self.se = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 2048),
            nn.Sigmoid()
        )
        
        # Head: Linear -> ReLU -> Dropout -> Linear
        self.head = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_p),
            nn.Linear(256, self.num_classes)
        )
        
        # Initialize head
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # Move to device
        self.to(device)

    def forward(self, x):
        # x: (B, C, H, W)
        x = x.float()
        
        # Backbone
        feat = self.backbone(x) # (B, 2048, H', W')
        
        # Global Average Pooling
        feat = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1) # (B, 2048)
        
        # SE attention
        feat = feat * self.se(feat)
        
        # Head
        out = self.head(feat)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        
        # Loss
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
        
        # Optimizer: SGD with Momentum
        # Differential LR: Backbone lower, Head higher
        base_lr = prm['lr']
        
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.se.parameters()) + list(self.head.parameters())
        
        # Ensure no overlap
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in head_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.1, 'weight_decay': self.weight_decay},
            {'params': head_params, 'lr': base_lr * self.head_lr_mult, 'weight_decay': self.weight_decay}
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=self.weight_decay
        )
        
        # We will implement a simple cosine decay over the single epoch if we want, 
        # but standard SGD is fine. Let's stick to constant LR for simplicity in the single pass, 
        # or maybe a small decay. The prompt allows choosing the schedule.
        # Let's use a linear decay for the head? No, keep it simple: constant.
        
    def _mixup(self, x, y):
        if self.mixup_alpha <= 0:
            return x, y
        lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample().item()
        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        
        # Return mixed x and the two labels for loss calculation
        return mixed_x, y_a, y_b, lam

    def learn(self, train_data):
        self.train()
        train_iter = iter(train_data)
        
        # We process one pass
        for inputs, labels in train_iter:
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad()
            
            # Apply Mixup
            if self.mixup_alpha > 0:
                mixed_inputs, y_a, y_b, lam = self._mixup(inputs, labels)
                outputs = self(mixed_inputs)
                loss = lam * self.criterion(outputs, y_a) + (1 - lam) * self.criterion(outputs, y_b)
            else:
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
            
            # Check for NaNs
            if not torch.isfinite(loss):
                continue
                
            loss.backward()
            
            # Gradient clipping
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            
            self.optimizer.step()
            
        gc.collect()