import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Helper: Load TorchVision Backbone
# -------------------------------------------------
class TorchVisionBackbone(nn.Module):
    def __init__(self, model_name, weights="DEFAULT", in_channels=3):
        super().__init__()
        # Adapter for input channels if needed
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        
        # Load model
        if hasattr(torchvision.models, "get_model"):
            self.model = torchvision.models.get_model(model_name, weights=weights)
        else:
            self.model = getattr(torchvision.models, model_name)(pretrained=True)
        
        # Extract features based on model family
        if model_name.startswith("efficientnet"):
            # EfficientNet: features -> classifier
            # We want the features block
            self.features = self.model.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            # EfficientNet classifier is Sequential(Linear, Dropout, Linear)
            # So classifier[0] is Linear
            if isinstance(self.model.classifier[0], nn.Linear):
                self.out_dim = self.model.classifier[0].in_features
            else:
                # Fallback: find first Linear in classifier
                for m in self.model.classifier:
                    if isinstance(m, nn.Linear):
                        self.out_dim = m.in_features
                        break
                else:
                    self.out_dim = None

        elif model_name.startswith("convnext"):
            # ConvNeXt: stem, stages, norm
            self.features = nn.Sequential(
                self.model.stem,
                self.model.stages,
                self.model.norm
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            # ConvNeXt features output is [B, C, H, W] after norm
            self.out_dim = self.model.features_dim
            
        elif model_name.startswith("regnet"):
            # RegNet: stem, blocks, head
            # RegNetY has stem, blocks, head
            # We want stem + blocks
            # Fix: RegNet models use 'blocks' attribute directly, but let's be safe.
            # In torchvision, RegNetY has: stem, blocks, head
            # However, some versions or specific instantiations might differ.
            # Let's check if 'blocks' exists. If not, try 'features' or similar.
            # Actually, torchvision RegNetY has: self.stem, self.blocks, self.head
            # But the error says 'RegNet' object has no attribute 'blocks'.
            # Let's inspect the model structure dynamically if 'blocks' fails.
            
            # Standard torchvision RegNetY structure:
            # self.stem = ...
            # self.blocks = nn.Sequential(...)
            # self.head = ...
            
            # If 'blocks' is missing, maybe it's named differently in the specific version?
            # Let's try to access 'blocks'. If it fails, we'll look for a Sequential module that looks like the body.
            
            try:
                # Try standard attribute
                self.features = nn.Sequential(
                    self.model.stem,
                    self.model.blocks
                )
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.out_dim = self.model.head.fc.in_features
            except AttributeError:
                # Fallback: Find the main body
                # RegNet might have different attribute names in some contexts or versions
                # Let's assume the structure is Stem -> Body -> Head
                # We will try to find a Sequential or ModuleList that is not stem or head.
                # Or simply use the whole model minus the head?
                # Let's try to grab 'features' if it exists? No, RegNet doesn't usually have 'features'.
                
                # Let's look at the children.
                # RegNetY:
                # 0. stem
                # 1. blocks
                # 2. head
                
                # If 'blocks' is not there, maybe it's 'features'?
                # Or maybe the model is wrapped?
                
                # Let's try a generic approach:
                # Take all modules except the last one (head) and the first one (stem)?
                # No, we need stem + body.
                
                # Let's check if 'features' exists.
                if hasattr(self.model, 'features'):
                    self.features = nn.Sequential(
                        self.model.stem,
                        self.model.features
                    )
                    self.pool = nn.AdaptiveAvgPool2d(1)
                    # Infer out_dim from head
                    if hasattr(self.model, 'head') and hasattr(self.model.head, 'fc'):
                        self.out_dim = self.model.head.fc.in_features
                    else:
                        self.out_dim = None
                else:
                    # Last resort: assume the second child is the body
                    children = list(self.model.children())
                    if len(children) >= 2:
                        self.features = nn.Sequential(
                            children[0], # Stem
                            children[1]  # Body
                        )
                        self.pool = nn.AdaptiveAvgPool2d(1)
                        # Infer out_dim from head (last child)
                        head = children[-1]
                        if hasattr(head, 'fc'):
                            self.out_dim = head.fc.in_features
                        else:
                            self.out_dim = None
                    else:
                        raise AttributeError("Could not determine RegNet structure")

        elif model_name.startswith("resnet"):
            # ResNet: conv1, bn1, relu, maxpool, layer1..4, avgpool, fc
            self.features = nn.Sequential(
                self.model.conv1,
                self.model.bn1,
                self.model.relu,
                self.model.maxpool,
                self.model.layer1,
                self.model.layer2,
                self.model.layer3,
                self.model.layer4
            )
            self.pool = self.model.avgpool
            self.out_dim = self.model.fc.in_features
            
        else:
            # Generic fallback: remove last module
            layers = list(self.model.children())
            self.features = nn.Sequential(*layers[:-1])
            self.pool = nn.AdaptiveAvgPool2d(1)
            # Guess out_dim by running a dummy pass or using a heuristic
            # For safety, we'll infer it in the Net class if needed, but let's try to be smart
            # Most torchvision models have a 'fc' or 'classifier' with in_features
            if hasattr(self.model, 'fc'):
                self.out_dim = self.model.fc.in_features
            elif hasattr(self.model, 'classifier'):
                # Find first Linear in classifier
                for m in self.model.classifier:
                    if isinstance(m, nn.Linear):
                        self.out_dim = m.in_features
                        break
                else:
                    self.out_dim = None # Will infer

    def forward(self, x):
        x = self.adapter(x)
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return x

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = True
        self.dropout_p = float(prm.get('dropout', 0.2))
        
        # Input channels
        in_ch = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        
        # 1. Backbone A: EfficientNet-B2 (Strong, ~9M params)
        self.backbone_a = TorchVisionBackbone("efficientnet_b2", weights="DEFAULT", in_channels=in_ch).to(device)
        
        # 2. Backbone B: RegNetY-1.6GF (~15M params).
        # EfficientNet-B2 (9M) + RegNetY-1.6GF (15M) = 24M.
        # Plus a small fusion head. This fits.
        
        self.backbone_b = TorchVisionBackbone("regnet_y_1_6gf", weights="DEFAULT", in_channels=in_ch).to(device)
        
        # 3. Fusion Head
        # We need to know the output dimensions of the backbones.
        # EfficientNet-B2 features -> 1408
        # RegNetY-1.6GF features -> 1280
        # Total dim = 1408 + 1280 = 2688
        
        # Let's infer dimensions dynamically to be safe
        self.infer_dimensions(in_shape, out_shape[0])
        
        # Set up scaler
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes):
        # Run a dummy pass to get dimensions
        C = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        H = in_shape[2] if len(in_shape) == 4 else in_shape[1]
        W = in_shape[3] if len(in_shape) == 4 else in_shape[2]
        
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W, device=self.device)
            feat_a = self.backbone_a(dummy)
            feat_b = self.backbone_b(dummy)
            
            dim_a = feat_a.shape[1]
            dim_b = feat_b.shape[1]
            total_dim = dim_a + dim_b
            
        # Build Fusion Head
        # Use a 2-layer MLP with dropout
        self.fusion_head = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(512, num_classes)
        ).to(self.device)
        
        # Initialize weights
        for m in self.fusion_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = x.float()
        
        # Process through both backbones
        feat_a = self.backbone_a(x)  # [B, dim_a]
        feat_b = self.backbone_b(x)  # [B, dim_b]
        
        # Fuse
        fused = torch.cat([feat_a, feat_b], dim=1)  # [B, total_dim]
        
        # Classify
        out = self.fusion_head(fused)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # Different learning rates for backbones and head
        # Backbones: lower lr
        # Head: higher lr
        
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        head_params = list(self.fusion_head.parameters())
        
        # Ensure no overlap
        backbone_ids = set(id(p) for p in backbone_params)
        head_params_filtered = [p for p in head_params if id(p) not in backbone_ids]
        
        param_groups = [
            {'params': backbone_params, 'lr': prm['lr'] * 0.1},
            {'params': head_params_filtered, 'lr': prm['lr']}
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4
        )
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # One pass
        for batch_idx, (inputs, labels) in enumerate(train_iter):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast("cuda", enabled=self.use_amp):
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
            
            if not torch.isfinite(loss):
                continue
                
            scaler.scale(loss).backward()
            
            # Gradient clipping
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            
            scaler.step(self.optimizer)
            scaler.update()
            
            # Stop after one pass (iter will exhaust)
        
        del train_iter
        gc.collect()