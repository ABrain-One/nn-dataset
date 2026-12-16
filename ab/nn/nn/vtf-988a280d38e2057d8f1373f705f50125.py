import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F
import gc

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.dropout_p = prm.get('dropout', 0.1)
        
        # Input adaptation: The training uses 256x256 inputs.
        # EfficientNet expects 224x224. We handle this via adaptive pooling at the end,
        # but we must ensure the input channels match.
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # 1. Input Projection (if channels differ)
        self.input_proj = nn.Identity()
        if in_channels != 3:
            self.input_proj = nn.Conv2d(in_channels, 3, kernel_size=1)
            
        # 2. Backbone: EfficientNet-B0 (small, fast, good features)
        # We strip the final classification head to get feature vectors.
        # EfficientNet-B0 has ~4M params.
        self.backbone = torchvision.models.efficientnet_b0(weights="DEFAULT")
        
        # EfficientNet-B0 forward returns a dict with 'out' being the features before pooling/classifier.
        # We will hook into the final feature layer (the one before the classifier).
        # Standard EfficientNet-B0 structure:
        # stem -> stage1 -> stage2 -> stage3 -> stage4 -> stage5 -> head
        # We want the output of stage5 (features) which is pooled by the head.
        
        # To be robust, we'll use a hook or just call the internal components.
        # Let's reconstruct the feature extraction part.
        # EfficientNet_B0:
        # self.features = nn.Sequential(...)
        # self.classifier = nn.Sequential(...)
        
        # We'll keep self.backbone.features and replace the classifier.
        self.backbone.classifier = nn.Identity()
        
        # The output of backbone(x) with classifier=Identity is the pooled feature vector.
        # For EfficientNet-B0, the pooled vector size is 1280.
        
        # 3. Auxiliary Branch: A lightweight CNN to capture spatial details lost in pooling?
        # Or a second backbone? The prompt mentions strong models are torchvision backbones.
        # Let's add a ResNet18 branch for diversity, but keep it small.
        # ResNet18 is ~11M params. Total ~15M. Safe.
        self.resnet = torchvision.models.resnet18(weights="DEFAULT")
        # Remove final FC
        self.resnet.fc = nn.Identity()
        # ResNet18 output is 512-dim vector.
        
        # 4. Fusion Head
        # EfficientNet-B0 features: 1280
        # ResNet18 features: 512
        # Total input to head: 1792
        
        # Add a small MLP for fusion and classification.
        hidden_dim = 512
        self.head = nn.Sequential(
            nn.Linear(1280 + 512, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(hidden_dim, out_shape[0])
        )
        
        # Initialize the head
        self._init_weights()

    def _init_weights(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x shape: (B, C, H, W)
        # Ensure float
        x = x.float()
        
        # Adapt channels
        x = self.input_proj(x)
        
        # EfficientNet Branch
        # EfficientNet expects 224x224. Input is 256x256.
        # The stem uses stride 4. 256/4 = 64.
        # EfficientNet handles arbitrary sizes via adaptive pooling in the head.
        # Since we removed the head, we need to ensure the features are pooled.
        # The 'features' module of EfficientNet outputs spatial features.
        # We need to pool them manually to get a fixed size vector.
        eff_feats = self.backbone.features(x)
        # Pool spatially
        eff_vec = F.adaptive_avg_pool2d(eff_feats, (1, 1)).flatten(1)
        
        # ResNet Branch
        # ResNet18 expects 224x224. Input is 256x256.
        # ResNet handles arbitrary sizes via adaptive avg pool in the final layer?
        # Actually, ResNet18's forward does:
        # x = self.conv1(x) ... x = self.avgpool(x) x = torch.flatten(x, 1)
        # self.avgpool is AdaptiveAvgPool2d((1,1)).
        # So resnet(x) with fc=Identity will return the flattened pooled features (512-dim).
        res_vec = self.resnet(x)
        
        # Fuse
        fused = torch.cat([eff_vec, res_vec], dim=1)
        
        # Classify
        out = self.head(fused)
        return out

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

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

def autocast_ctx(enabled=True):
    return torch.amp.autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return torch.amp.GradScaler("cuda", enabled=enabled)

# Update Net init to include use_amp
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.dropout_p = prm.get('dropout', 0.1)
        self.use_amp = prm.get('use_amp', False)
        
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        self.input_proj = nn.Identity()
        if in_channels != 3:
            self.input_proj = nn.Conv2d(in_channels, 3, kernel_size=1)
            
        self.backbone = torchvision.models.efficientnet_b0(weights="DEFAULT")
        self.backbone.classifier = nn.Identity()
        
        self.resnet = torchvision.models.resnet18(weights="DEFAULT")
        self.resnet.fc = nn.Identity()
        
        hidden_dim = 512
        self.head = nn.Sequential(
            nn.Linear(1280 + 512, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(hidden_dim, out_shape[0])
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x.float()
        x = self.input_proj(x)
        
        eff_feats = self.backbone.features(x)
        eff_vec = F.adaptive_avg_pool2d(eff_feats, (1, 1)).flatten(1)
        
        res_vec = self.resnet(x)
        
        fused = torch.cat([eff_vec, res_vec], dim=1)
        
        out = self.head(fused)
        return out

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
