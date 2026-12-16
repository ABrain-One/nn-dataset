import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
import gc

# Helper Classes for Donor Ideas

class ResBlock(nn.Module):
    """
    DONOR B IDEA: ResNet Residual Block (Bottleneck)
    """
    def __init__(self, block, shortcut):
        super(ResBlock, self).__init__()
        self.block = block
        self.shortcut = shortcut
        
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.block(x)
        out += identity
        return F.relu(out, inplace=True)

class SEBlock(nn.Module):
    """
    DONOR A IDEA: Squeeze-and-Excitation (from EfficientNet)
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.use_amp = False
        
        # Determine input channels (CIFAR-10 is 3)
        in_channels = in_shape[0] if len(in_shape) == 3 else 3
        
        # Dropout rate from hyperparameters
        self.dropout_p = prm.get('dropout', 0.0)
        
        # --- DONOR A IDEA: EfficientNet-style SE (Squeeze-and-Excitation) Gating ---
        # We implement a lightweight SE block to modulate channel features.
        # This is a key structural component of EfficientNet (often a top performer).
        # We apply this to the custom stream's 128-channel stage.
        
        # --- DONOR B IDEA: ResNet-style Bottleneck with Skip Connections ---
        # We implement a standard ResNet Bottleneck block (1x1 -> 3x3 -> 1x1) with
        # a projection shortcut. This is the core building block of ResNet.
        
        # --- Model to Improve / Base Architecture: Hybrid Fusion ---
        # We use a torchvision backbone (ResNet18) as the "strong" base.
        # We fuse it with a custom lightweight stream that uses the Donor ideas.
        
        # 1. Base Backbone: ResNet18 (Strong CIFAR-10 performer)
        # We strip the final FC layer to get features.
        self.backbone = torchvision.models.resnet18(weights="DEFAULT")
        # Remove the final fully connected layer
        self.backbone_features = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # 2. Custom Stream: Lightweight CNN using Donor Ideas
        # Input: 3 channels
        # Stage 1: Standard Conv to get to 64 channels
        self.custom_conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.custom_bn1 = nn.BatchNorm2d(64)
        
        # Custom Stream Design:
        # Conv 3x3 s1 -> 64 ch, HxW
        # Conv 3x3 s2 -> 128 ch, H/2 x W/2
        # ResBlock (Donor B) 128->128, s1 -> 128 ch, H/2 x W/2
        # SE Block (Donor A) on 128 ch
        # Conv 3x3 s2 -> 128 ch, H/4 x W/4
        # Conv 3x3 s2 -> 128 ch, H/8 x W/8
        # Conv 3x3 s2 -> 128 ch, H/16 x W/16
        
        self.custom_conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.custom_bn2 = nn.BatchNorm2d(128)
        
        # Donor B: ResNet Bottleneck (Identity shortcut, no projection needed if we handle dims)
        # Input to ResBlock: 128 ch
        # Output: 128 ch (stride 1 inside block)
        self.res_block_1 = self._make_res_block(128, 128, stride=1)
        
        # Donor A: SE Block
        self.se_block_1 = self._make_se_block(128)
        
        self.custom_conv3 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.custom_bn3 = nn.BatchNorm2d(128)
        
        self.custom_conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.custom_bn4 = nn.BatchNorm2d(128)
        
        self.custom_conv5 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.custom_bn5 = nn.BatchNorm2d(128)
        
        # Dropout layer to utilize the 'dropout' hyperparameter
        self.dropout = nn.Dropout(p=self.dropout_p)
        
        # Fusion Classifier
        # Backbone outputs 512 features (pooled to 1x1)
        # Custom stream outputs 128 features (pooled to 1x1)
        # Total features: 512 + 128 = 640
        self.classifier = nn.Linear(512 + 128, out_shape[0])
        
        self._init_weights()

    def _make_res_block(self, in_ch, out_ch, stride=1):
        # DONOR B: ResNet Bottleneck
        # 1x1 (reduce) -> 3x3 (expand) -> 1x1 (expand)
        expansion = 4
        mid_ch = out_ch // expansion
        
        conv1 = nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False)
        bn1 = nn.BatchNorm2d(mid_ch)
        conv2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        bn2 = nn.BatchNorm2d(mid_ch)
        conv3 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        bn3 = nn.BatchNorm2d(out_ch)
        
        shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        
        block = nn.Sequential(
            conv1, bn1, nn.ReLU(inplace=True),
            conv2, bn2, nn.ReLU(inplace=True),
            conv3, bn3
        )
        
        return ResBlock(block, shortcut)

    def _make_se_block(self, channels, reduction=16):
        # DONOR A: Squeeze-and-Excitation
        return SEBlock(channels, reduction)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x is (B, 3, H, W)
        
        # 1. Backbone Stream (ResNet18)
        # ResNet18 expects 224x224 typically, but torchvision models are adaptive.
        # We pass x directly.
        feat_b = self.backbone_features(x)
        feat_b = F.adaptive_avg_pool2d(feat_b, (1, 1))
        feat_b = feat_b.flatten(1) # (B, 512)
        
        # 2. Custom Stream (Donor A + Donor B)
        x_c = self.custom_conv1(x)
        x_c = self.custom_bn1(x_c)
        x_c = F.relu(x_c, inplace=True)
        
        # Downsample to H/2
        x_c = self.custom_conv2(x_c)
        x_c = self.custom_bn2(x_c)
        x_c = F.relu(x_c, inplace=True)
        
        # Apply Donor B (ResNet Bottleneck)
        x_c = self.res_block_1(x_c)
        
        # Apply Donor A (SE Block)
        x_c = self.se_block_1(x_c)
        
        # Further downsampling
        x_c = self.custom_conv3(x_c)
        x_c = self.custom_bn3(x_c)
        x_c = F.relu(x_c, inplace=True)
        
        x_c = self.custom_conv4(x_c)
        x_c = self.custom_bn4(x_c)
        x_c = F.relu(x_c, inplace=True)
        
        x_c = self.custom_conv5(x_c)
        x_c = self.custom_bn5(x_c)
        x_c = F.relu(x_c, inplace=True)
        
        # Pool to 1x1
        feat_c = F.adaptive_avg_pool2d(x_c, (1, 1))
        feat_c = feat_c.flatten(1) # (B, 128)
        
        # Fusion
        fused = torch.cat([feat_b, feat_c], dim=1)
        
        # Apply Dropout
        fused = self.dropout(fused)
        
        out = self.classifier(fused)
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

# Helper functions that are likely provided by the environment or defined globally
# Since the prompt implies these are part of the "fixed training" infrastructure,
# we define them here to ensure the file is complete and runnable if needed,
# but the core logic relies on the Net class.

def make_scaler(enabled=False):
    if enabled:
        return torch.cuda.amp.GradScaler()
    return None

def autocast_ctx(enabled=False):
    if enabled:
        return torch.cuda.amp.autocast()
    return torch.cuda.amp.autocast(enabled=False)