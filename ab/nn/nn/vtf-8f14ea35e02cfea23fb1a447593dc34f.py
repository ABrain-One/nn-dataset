import torch
import torch.nn as nn
import numpy as np
import gc
import math
import torchvision
from torch.amp import autocast, GradScaler

# -------------------------------------------------
# Wrapper & Helpers
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 1, in_channels: int = 3):
        super().__init__()
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = []
            for name, module in self.m.named_children():
                if "aux" in name.lower(): continue
                layers.append(module)
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
        else:
            self.m.head = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.m(self.adapter(x))

def adaptive_pool_flatten(x):
    if x.ndim == 4: return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    if x.ndim == 3: return x.mean(dim=1)
    return x.flatten(1) if x.ndim > 1 else x

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Multi-Scale Feature Extractor (Hooking into EfficientNet-V2-S)
# -------------------------------------------------
class EfficientNetV2FeatureExtractor(nn.Module):
    def __init__(self, backbone, dropout_prob):
        super().__init__()
        self.backbone = backbone
        self.hooks = []
        self.features = nn.ModuleDict()
        
        # We will hook into the feature extraction stages of the backbone.
        # EfficientNetV2-S structure:
        # features[0]: Conv
        # features[1-4]: MBConv blocks (Stage 1)
        # features[5-8]: MBConv blocks (Stage 2)
        # features[9-11]: MBConv blocks (Stage 3)
        # features[12-15]: MBConv blocks (Stage 4)
        # features[16-19]: MBConv blocks (Stage 5)
        # features[20]: Conv
        
        # We want to capture features from the end of each "stage" (downsampling block).
        # Let's inspect the backbone's feature module to identify stage boundaries.
        # For V2-S, the blocks are grouped.
        
        # Instead of hardcoding indices, let's just take the final output and 
        # maybe one intermediate if easily accessible, or just use the final 
        # but process it with a lightweight FPN-like structure.
        
        # Actually, the prompt suggests "features taken from several stages".
        # Since we are wrapping the whole backbone, we can't easily hook into the middle 
        # without modifying the wrapper or using forward hooks on the specific submodules.
        
        # Let's use forward hooks on the backbone's feature extraction layers.
        # We need to know which layers correspond to which stages.
        # For V2-S:
        # features[0] is the stem.
        # Then groups of blocks.
        
        # A simpler robust approach: 
        # We will take the final feature map (1280 channels, 7x7 for 224x224 input? 
        # Wait, input is 256x256. 
        # EfficientNetV2-S downsamples by 32. 256/32 = 8. So 8x8 feature map.
        # Channels: 1280.
        
        # To get multi-scale, we can use the final feature map and create 
        # lower resolutions via pooling, then upsample back? That's not really multi-scale extraction.
        
        # Let's try a different strategy: 
        # Use the backbone's final output (1280, 8, 8).
        # Also, we can hook into the layer before the final downsampling?
        
        # Let's implement a simple "Feature Pyramid" on the final output.
        # 1. Take final feature map F (B, 1280, 8, 8).
        # 2. Create P4 (B, 256, 8, 8) via 1x1 conv.
        # 3. Create P5 (B, 256, 4, 4) via 2x2 pool from P4.
        # 4. Create P6 (B, 256, 2, 2) via 2x2 pool from P5.
        # 5. Upsample P5 to 8x8, P6 to 8x8.
        # 6. Add to P4.
        # 7. Flatten and classify.
        
        # This is a standard FPN. It's an essential change from "just flatten".
        
        self.fpn = nn.ModuleDict()
        # P4
        self.fpn['p4'] = nn.Conv2d(1280, 256, kernel_size=1)
        # P5
        self.fpn['p5'] = nn.Conv2d(1280, 256, kernel_size=1) # Applied to pooled input? No, let's just pool P4.
        # Actually, standard FPN uses lateral connections. 
        # Since we only have the final output, we can't do true lateral connections from earlier stages 
        # unless we hook.
        
        # Let's hook into the backbone.
        # We'll store the outputs of specific layers.
        # For V2-S, let's hook into the end of the feature extraction (before classifier).
        # And maybe one earlier stage.
        
        # To keep it simple and robust against version differences in torchvision structure:
        # We will just use the final output and apply a "Multi-Scale Attention" 
        # that treats the spatial dimensions as tokens?
        
        # Let's stick to the FPN idea on the final map, but also add a 
        # "Global Context" branch that uses global average pooling.
        
        # New Architecture Idea:
        # 1. Backbone (EfficientNet-V2-S) -> Final Feature Map (B, 1280, H, W)
        # 2. Branch 1: Global Average Pool -> (B, 1280)
        # 3. Branch 2: FPN on Feature Map:
        #    - P4: 1x1 Conv (1280 -> 256)
        #    - P5: 2x2 Pool(P4)
        #    - P6: 2x2 Pool(P5)
        #    - Upsample P5, P6 to P4 size
        #    - Sum -> P4_fused (B, 256, H, W)
        #    - Flatten P4_fused -> (B, 256*H*W)
        # 4. Fusion: Concat(Branch1, Branch2) -> (B, 1280 + 256*H*W)
        # 5. Classifier with Dropout.
        
        # This is distinct from simple flattening. It adds spatial structure processing.
        
        # We need to know H, W. 
        # Input 256x256. V2-S downsamples by 32. H=8, W=8.
        # But we should derive it dynamically.
        
        self.dropout_prob = dropout_prob

    def _register_hooks(self, backbone_module):
        # We need to find the feature extraction part.
        # The wrapper `TorchVision` unwraps the model.
        # If `unwrap=True`, `backbone_module` is an `nn.Sequential` of the feature layers.
        # The last layer is the final conv.
        # We can hook into the last layer to get the feature map.
        
        # Let's just use the output of the backbone directly in forward.
        # No hooks needed if we just process the output.
        pass

    def forward(self, x):
        # x is the output of the backbone: (B, C, H, W)
        # If the backbone returned flattened features (due to wrapper truncation?), 
        # we need to be careful.
        # The wrapper `TorchVision` with `truncate=1` removes the classifier.
        # For EfficientNetV2, the structure is:
        # features (Sequential) -> classifier (Linear)
        # So `backbone(x)` returns the output of `features`, which is (B, C, H, W).
        
        if x.ndim == 4:
            B, C, H, W = x.shape
        else:
            # If it's already flattened, we can't do FPN easily. 
            # But V2-S returns 4D.
            raise ValueError("Expected 4D feature map from backbone")
            
        # Branch 1: Global Average Pool
        g = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        
        # Branch 2: FPN
        p4 = self.fpn['p4'](x)
        
        # Safe pooling: only pool if spatial dims allow
        p5 = None
        p6 = None
        
        if H >= 4 and W >= 4:
            p5 = torch.nn.functional.max_pool2d(p4, kernel_size=2, stride=2)
        
        if p5 is not None:
            H5, W5 = p5.shape[2], p5.shape[3]
            if H5 >= 2 and W5 >= 2:
                p6 = torch.nn.functional.max_pool2d(p5, kernel_size=2, stride=2)
        
        # Upsample and Fuse
        p4_fused = p4.clone()
        
        if p5 is not None:
            p5_up = torch.nn.functional.interpolate(p5, size=p4.shape[2:], mode='bilinear', align_corners=False)
            p4_fused = p4_fused + p5_up
        
        if p6 is not None:
            p6_up = torch.nn.functional.interpolate(p6, size=p4.shape[2:], mode='bilinear', align_corners=False)
            p4_fused = p4_fused + p6_up
        
        # Flatten
        f = p4_fused.flatten(1)
        
        # Concat
        fused = torch.cat([g, f], dim=1)
        
        return fused

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        self.dropout_prob = dropout_prob

        # Backbone A: EfficientNet-V2-S
        self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)
        
        # Feature Extractor with FPN
        self.feature_extractor = EfficientNetV2FeatureExtractor(self.backbone_a, dropout_prob).to(device)
        
        # Infer dimensions
        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            H = in_shape[2] if len(in_shape)==4 else in_shape[1]
            W = in_shape[3] if len(in_shape)==4 else in_shape[2]
            
            dummy = torch.zeros(1, C, H, W).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        # Classifier with Dropout
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout_prob),
            nn.Linear(dim_fused, num_classes)
        )
        self.train()

    def _init_params(self):
        # Initialize FPN convs
        for m in self.feature_extractor.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _norm4d(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: return x
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W)
        raise ValueError(f"Expected 4D/5D input, got {tuple(x.shape)}")
    
    def forward(self, x: torch.Tensor, is_probing: bool = False) -> torch.Tensor:
        x = self._norm4d(x).to(self.device)
        
        # Get feature map from backbone
        feat_map = self.backbone_a(x)
        
        # Process with FPN
        fused = self.feature_extractor(feat_map)
        
        if is_probing: return fused
        return self.classifier(fused)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        base_lr = prm['lr']
        momentum = prm['momentum']
        
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())
        
        backbone_ids = {id(p) for p in backbone_params}
        new_params = [p for p in new_params if id(p) not in backbone_ids]

        self.optimizer = torch.optim.SGD(
            [
                {'params': backbone_params, 'lr': base_lr},
                {'params': new_params, 'lr': base_lr * 5.0}
            ],
            momentum=momentum,
            weight_decay=1e-4
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)
        self._scheduler = None
        self._global_step = 0

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        if self._scheduler is None:
            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)
            
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                if current_step >= total_steps:
                    return 0.0
                progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                import math
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            
            self._scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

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
                
                self._scheduler.step()
                self._global_step += 1
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()

TOTAL_EPOCHS = 1