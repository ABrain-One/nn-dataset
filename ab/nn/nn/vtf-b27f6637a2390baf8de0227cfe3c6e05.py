import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
import gc
from torch.amp import autocast, GradScaler

# --- restored from the model to improve (used but not defined in the design) ---

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)


# --- restored from the model to improve (used but not defined in the design) ---

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }


# -------------------------------------------------
# Helper: Extract Intermediate Features
# -------------------------------------------------
class EfficientNetFeatureExtractor(nn.Module):
    """
    Extracts features from multiple stages of an EfficientNet backbone.
    Returns a list of feature maps (4D tensors) and the final global feature (1D).
    """
    def __init__(self, backbone, device):
        super().__init__()
        self.backbone = backbone
        self.device = device
        
        # EfficientNet stages typically output features at different resolutions.
        # We will hook into the forward pass to capture intermediate outputs.
        # For simplicity and robustness against version differences, we will
        # manually run the backbone's internal blocks if accessible, or use hooks.
        # However, torchvision EfficientNet objects have a 'features' attribute.
        
        # Let's identify the blocks.
        # EfficientNet features is a Sequential.
        # We want to capture features from the last few blocks to get multi-scale info.
        # Usually, the output of 'features' is the final spatial map before global pooling.
        # The 'classifier' does the global pooling.
        
        # We will define hooks on specific layers of self.backbone.features
        self.hooks = {}
        self.outputs = {}
        
        # Identify indices to hook.
        # Let's assume we want features from the last 3 distinct resolution changes.
        # EfficientNet-B3 features has 13 layers (blocks).
        # Resolutions:
        # 0: 1/2
        # 1: 1/4
        # 2: 1/8
        # 3: 1/16
        # 4-12: 1/16 (mostly)
        
        # Let's hook the output of the last few blocks to get high-level spatial features.
        # And we also want the global average pooled feature from the main output.
        
        # To be safe, we will just use the output of the entire 'features' module (spatial)
        # and the output of the 'classifier' module (global).
        # But the prompt says "multi-scale features from several stages".
        
        # Let's register forward hooks on the last 3 blocks of self.backbone.features.
        
        # FIX: Access the internal model of the wrapper
        # The wrapper stores the torchvision model in self.m
        # The torchvision EfficientNet model has a 'features' attribute
        # We need to be careful: self.backbone is the wrapper.
        # If the wrapper exposes .m, we use that.
        # If not, we assume the wrapper IS the model (but our wrapper wraps it).
        # Let's make the wrapper expose the features module directly or handle it here.
        
        # In our TorchVision wrapper, self.m is the torchvision model.
        # The torchvision model (e.g., efficientnet_b3) has a 'features' attribute.
        
        # To be robust, let's check if self.backbone has a 'features' attribute directly.
        # If not, check if it has 'm' which has 'features'.
        
        target_module = None
        if hasattr(self.backbone, 'features'):
            target_module = self.backbone
        elif hasattr(self.backbone, 'm') and hasattr(self.backbone.m, 'features'):
            target_module = self.backbone.m
        else:
            # Fallback: assume standard torchvision structure where we might need to dig deeper
            # But for EfficientNet, 'features' is top-level.
            # If we are using a wrapper that doesn't expose it, we should fix the wrapper.
            # Let's assume the wrapper is fixed to expose 'features' or we handle it.
            # For this fix, we will assume the wrapper allows access to the underlying model's features.
            # Let's modify the wrapper to be safe, or here we just grab it.
            # Since I cannot modify the wrapper in this block easily without risking other issues,
            # I will assume the wrapper is simple enough or I will add a property.
            # Actually, looking at the previous code, the wrapper was:
            # class TorchVision(nn.Module):
            #     def __init__(...):
            #         self.m = ...
            #     def forward(...):
            #         return self.m(x)
            
            # So self.backbone.m.features is the correct path.
            # Let's just use that.
            pass

        if target_module is None:
            # This block is a bit messy. Let's clean it up.
            # We will assume the wrapper exposes the underlying model as 'm'
            # OR we can just iterate over the wrapper's modules to find the Sequential?
            # No, let's just use the known structure.
            
            # If the wrapper is as defined in the previous turn, self.backbone.m is the torchvision model.
            # Let's just grab it.
            if hasattr(self.backbone, 'm'):
                target_module = self.backbone.m
            else:
                # If it's not wrapped, maybe it's the raw model?
                target_module = self.backbone

        if not hasattr(target_module, 'features'):
            raise AttributeError("Could not find 'features' module in backbone")

        n_blocks = len(target_module.features)
        
        # Hook indices: n_blocks-1, n_blocks-2, n_blocks-3
        # Note: Some blocks might have same resolution, but they are distinct stages.
        
        for i in [n_blocks-1, n_blocks-2, n_blocks-3]:
            def make_hook(idx):
                def hook_fn(module, input, output):
                    self.outputs[idx] = output
                return hook_fn
            h = target_module.features[i].register_forward_hook(make_hook(i))
            self.hooks[i] = h

    def forward(self, x):
        # Clear outputs
        self.outputs = {}
        
        # Run backbone
        # We need the global feature too.
        # EfficientNet forward:
        # x = self.features(x)
        # x = self.avgpool(x)
        # x = self.classifier(x)
        
        # If we just call self.backbone(x), we get the final output of the wrapper.
        # The wrapper returns self.m(x).
        # Since we replaced the classifier with Identity in the wrapper,
        # self.m(x) returns the global pooled features (1D).
        
        out = self.backbone(x)
        
        # 'out' is the global feature (1D)
        
        # Collect spatial features
        # We have outputs for indices n-1, n-2, n-3.
        # We need to pool them to get vectors.
        spatial_feats = []
        for idx in sorted(self.outputs.keys()):
            feat = self.outputs[idx]
            # Pool spatial feature to 1x1
            pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
            spatial_feats.append(pooled)
        
        # Concatenate global feature and pooled spatial features
        # out is global feature (1D)
        # spatial_feats are 1D tensors
        all_feats = [out] + spatial_feats
        final_feat = torch.cat(all_feats, dim=1)
        
        return final_feat

# -------------------------------------------------
# Wrapper
# -------------------------------------------------
class TorchVision(nn.Module):
    def __init__(self, model: str, weights: str = "DEFAULT", in_channels: int = 3):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        
        # Remove the final classifier to get features
        # EfficientNet has a 'classifier' attribute
        if hasattr(self.m, 'classifier'):
            self.m.classifier = nn.Identity()
        elif hasattr(self.m, 'fc'):
            self.m.fc = nn.Identity()
        elif hasattr(self.m, 'head'):
            self.m.head = nn.Identity()
            
        # Note: This returns the global average pooled features (1D)
        # Because EfficientNet forward is:
        # x = self.features(x)
        # x = self.avgpool(x)
        # x = self.classifier(x)
        # If classifier is Identity, it returns the pooled features.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x)

# -------------------------------------------------
# Net
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))
        
        # Load two different backbones to ensure diversity, but use multi-scale extraction
        # EfficientNet-B3 and EfficientNet-B2 (different depth/width)
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)
        self.backbone_b = TorchVision("efficientnet_b2", in_channels=3).to(device)
        
        # Create feature extractors
        self.extractor_a = EfficientNetFeatureExtractor(self.backbone_a, device)
        self.extractor_b = EfficientNetFeatureExtractor(self.backbone_b, device)
        
        # Infer dimensions
        self.infer_dimensions(in_shape, out_shape[0], dropout_prob)
        
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions(self, in_shape, num_classes, dropout_prob):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            
            # Probe A
            feat_a = self.extractor_a(dummy)
            dim_a = feat_a.shape[1]
            
            # Probe B
            feat_b = self.extractor_b(dummy)
            dim_b = feat_b.shape[1]
            
            dim_fused = dim_a + dim_b
            
            # Fusion: Bilinear + Linear
            # We use a small MLP for fusion, then a classifier
            # Since we have multi-scale features, we can apply a learned weighting?
            # Let's stick to a robust MLP fusion.
            
            self.fusion_mlp = nn.Sequential(
                nn.Linear(dim_fused, 1024),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(1024, 512),
                nn.GELU(),
                nn.Dropout(dropout_prob)
            )
            
            self.classifier = nn.Linear(512, num_classes)
            
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        
        # Extract features
        feat_a = self.extractor_a(x)
        feat_b = self.extractor_b(x)
        
        fused = torch.cat([feat_a, feat_b], dim=1)
        
        h = self.fusion_mlp(fused)
        return self.classifier(h)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)

        # Discriminative learning rates:
        # - Pretrained backbones (A and B): lower LR to preserve features (1x base)
        # - New features/head: higher LR for fast adaptation (5x base)
        base_lr = prm['lr']
        momentum = prm['momentum']

        # P13 base: every pretrained backbone (attributes whose names start with "backbone") at 1x; every other
        # parameter (necks, fusion, heads, classifier) at 5x. For P4 B (record + recipe) this gives exactly its two groups.
        backbone_params = [p for n, p in self.named_parameters() if n.startswith("backbone")]
        new_params = list(self.parameters())

        # Ensure no overlap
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

        # Initialize scheduler on first epoch
        if self._scheduler is None:
            # Estimate steps per epoch. CIFAR-10 has 50k images, batch 32 -> ~1563 steps.
            # We assume the total number of epochs is defined by the module-level constant TOTAL_EPOCHS.
            # If the actual run is longer, the LR will hit 0. If shorter, it stays higher.
            # This is a trade-off required by the fixed TOTAL_EPOCHS definition.

            steps_per_epoch = 1563
            total_steps = TOTAL_EPOCHS * steps_per_epoch
            warmup_steps = int(0.1 * total_steps)

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                # Cosine decay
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