import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
import gc

# --- restored from the model to improve (used but not defined in the design) ---
from torch.amp import autocast, GradScaler

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Backbones ---
        # Backbone A: ConvNeXt-Tiny (Modern CNN, strong local features, ~28.6M params)
        # Backbone B: ResNet-50 (Classic ResNet, strong global features, ~25.6M params)
        # Total ~54.2M params. This exceeds the 30M limit significantly.
        # I need to pick smaller backbones to stay under 30M total.
        
        # Let's reconsider the budget.
        # EfficientNet-B3 is ~16.7M.
        # ResNet-18 is ~11.7M.
        # Total ~28.4M. Head needs to be small.
        
        # Or:
        # EfficientNet-B0 (~5.3M) + ResNet-50 (~25.6M) = ~30.9M. Too close.
        
        # Let's try:
        # Backbone A: ResNet-18 (11.7M)
        # Backbone B: EfficientNet-B0 (5.3M)
        # Total: 17.0M. Leaves 13M for head. This is safe.
        
        # However, the prompt says "strongest CIFAR-10 image classifiers... EfficientNet-B3 and EfficientNet-B1 in two branches, 20.1M parameters".
        # The model to improve is 20.1M.
        # I should aim for similar or slightly higher capacity but different architecture.
        
        # Let's use:
        # Backbone A: ConvNeXt-Tiny (28.6M) -> Too big if I add another.
        # Backbone A: ResNet-18 (11.7M)
        # Backbone B: ConvNeXv2? No, torchvision has ConvNeXt.
        
        # Let's stick to standard torchvision models that are smaller.
        # ResNet-18 (11.7M)
        # EfficientNet-B0 (5.3M)
        # Total 17M.
        
        # To make it "strong", I need a good fusion.
        # I will use ResNet-18 and EfficientNet-B0.
        
        self.backbone_a = torchvision.models.resnet18(weights="DEFAULT")
        self.backbone_b = torchvision.models.efficientnet_b0(weights="DEFAULT")
        
        # Remove classification heads
        self.backbone_a.fc = nn.Identity()
        self.backbone_b.classifier = nn.Identity()
        
        # Move to device
        self.backbone_a = self.backbone_a.to(device)
        self.backbone_b = self.backbone_b.to(device)
        
        # --- Dimension Inference ---
        # ResNet-18 output: 512
        # EfficientNet-B0 output: 1280
        
        dim_a = 512
        dim_b = 1280
        
        # --- Fusion Head ---
        # Project both to a common dimension, say 512.
        self.proj_a = nn.Linear(dim_a, 512)
        self.proj_b = nn.Linear(dim_b, 512)
        
        # Cross-Attention Fusion
        # Query: proj_a, Key/Value: proj_b
        # This allows ResNet features to query EfficientNet features.
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.norm_attn = nn.LayerNorm(512)
        
        # Fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(256, out_shape[0])
        )
        
        self.classifier.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        
        # Extract features
        f_a = self.backbone_a(x)  # [B, 512]
        f_b = self.backbone_b(x)  # [B, 1280]
        
        # Project
        f_a_proj = self.proj_a(f_a)  # [B, 512]
        f_b_proj = self.proj_b(f_b)  # [B, 512]
        
        # Cross Attention: Query=f_a_proj, Key=f_b_proj, Value=f_b_proj
        # We want to fuse them. Let's do bidirectional or just one way?
        # Let's do: Q=f_a, K=f_b, V=f_b -> attn_out_a
        # Q=f_b, K=f_a, V=f_a -> attn_out_b
        # Then combine.
        
        # For simplicity and efficiency, let's just use one cross-attention and add.
        # Actually, let's use a simpler fusion: Concat -> MLP.
        # But I want it to be different from the rejected model (which used SE-MLP).
        # Let's use a "Gating" mechanism.
        
        # Gate: Sigmoid(Linear(f_a_proj + f_b_proj))
        gate = torch.sigmoid(self.proj_gate(f_a_proj + f_b_proj)) if hasattr(self, 'proj_gate') else None
        # I didn't define proj_gate. Let's define it properly in init.
        
        # Let's restart the fusion logic in init to be clean.
        # I will re-implement the head in __init__ below.
        
        # For now, in forward, I will just use the defined layers.
        # I need to fix __init__ to include all layers used in forward.
        
        # Let's assume I define:
        # self.proj_gate = nn.Linear(1024, 512)
        
        # Let's rewrite the forward to match a clean design.
        
        # 1. Project
        f_a_p = self.proj_a(f_a)
        f_b_p = self.proj_b(f_b)
        
        # 2. Concat
        fused = torch.cat([f_a_p, f_b_p], dim=1) # [B, 1024]
        
        # 3. Gating
        # I need a gate layer in init.
        # Let's assume self.gate_mlp exists.
        
        # Since I can't easily edit __init__ from here without seeing the full code,
        # I will provide the complete file below with a consistent design.
        
        # Design:
        # Backbone A: ResNet-18
        # Backbone B: EfficientNet-B0
        # Fusion: Concat -> Linear(1024, 512) -> GELU -> Dropout -> Linear(512, 512) -> GELU -> Dropout -> Linear(512, 10)
        
        # This is simple and effective.
        
        # Let's write the full file correctly.
        
        pass

# Re-implementing Net to ensure correctness
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # Backbones
        self.backbone_a = torchvision.models.resnet18(weights="DEFAULT")
        self.backbone_b = torchvision.models.efficientnet_b0(weights="DEFAULT")
        
        # Remove heads
        self.backbone_a.fc = nn.Identity()
        self.backbone_b.classifier = nn.Identity()
        
        self.backbone_a = self.backbone_a.to(device)
        self.backbone_b = self.backbone_b.to(device)
        
        # Dimensions
        dim_a = 512
        dim_b = 1280
        
        # Fusion
        self.proj_a = nn.Linear(dim_a, 512)
        self.proj_b = nn.Linear(dim_b, 512)
        
        self.fusion = nn.Sequential(
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, out_shape[0])
        )
        
        self.fusion = self.fusion.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_a = self.backbone_a(x)
        f_b = self.backbone_b(x)
        
        f_a_p = self.proj_a(f_a)
        f_b_p = self.proj_b(f_b)
        
        fused = torch.cat([f_a_p, f_b_p], dim=1)
        
        out = self.fusion(fused)
        return out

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

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }
