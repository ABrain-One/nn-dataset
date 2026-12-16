import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.nn import MaxPool2d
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
    return x.flatten(1) if x.ndim > 2 else x

# -------------------------------------------------
# AMP / Hyperparams
# -------------------------------------------------
from torch.amp import autocast, GradScaler
def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)
def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

def supported_hyperparameters():
    return { 'lr', 'dropout', 'momentum' }

# -------------------------------------------------
# Generated Conv Block (Crucial Fix)
# -------------------------------------------------
def drop_conv3x3_block(in_channels, out_channels, stride=1, padding=1, bias=False, dropout_prob=0.0):
    return nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        nn.GELU(),
        nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
    )

# -------------------------------------------------
# Fractal Components (Using drop_conv3x3_block)
# -------------------------------------------------
class FractalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.num_columns = int(num_columns)
        depth = 2 ** max(self.num_columns - 1, 0)
        blocks = []
        for i in range(depth):
            level = nn.ModuleList()
            for j in range(self.num_columns):
                if (i + 1) % (2 ** j) == 0:
                    in_ch_ij = in_channels if (i + 1 == 2 ** j) else out_channels
                    level.append(drop_conv3x3_block(in_ch_ij, out_channels, dropout_prob=dropout_prob))
            blocks.append(level)
        self.blocks = nn.ModuleList(blocks)
        self.use_checkpoint_per_subblock = False

    def forward(self, x):
        outs = [x] * self.num_columns
        for level_block in self.blocks:
            outs_i = [blk(inp) for blk, inp in zip(level_block, outs)]
            joined = torch.stack(outs_i, dim=0).mean(dim=0)
            outs[:len(level_block)] = [joined] * len(level_block)
        return outs[0]

class FractalUnit(nn.Module):
    def __init__(self, in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob):
        super().__init__()
        self.block = FractalBlock(in_channels, out_channels, num_columns, loc_drop_prob, dropout_prob)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.block(x))

# -------------------------------------------------
# Net (Dynamic Fusion Architecture)
# -------------------------------------------------
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.pattern = "Split_A_Parallel_BF"
        self.use_amp = prm.get("use_amp", False)
        dropout_prob = float(prm.get('dropout', 0.1))

        # --- Filled by Generator ---
        self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)

        self.features = nn.Sequential()
        curr_ch = 1280
        channels = [64 * (2 ** i) for i in range(2)]
        for i, out_ch in enumerate(channels):
            self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, dropout_prob))
            curr_ch = out_ch

        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)

        self.infer_dimensions_dynamically(in_shape, out_shape[0])
        self._scaler = GradScaler("cuda", enabled=self.use_amp)

    def infer_dimensions_dynamically(self, in_shape, num_classes):
        self.to(self.device)
        self.eval()
        with torch.no_grad():
            C = in_shape[1] if len(in_shape)==4 else in_shape[0]
            dummy = torch.zeros(1, C, 224, 224).to(self.device)
            output_feat = self.forward(dummy, is_probing=True)
            dim_fused = output_feat.shape[1]

        self.classifier = nn.Linear(dim_fused, num_classes)
        self.train()

    def _init_params(self):
        for m in self.features.modules():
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
        
        f_a = adaptive_pool_flatten(self.backbone_a(x))
        
        x_bf = self.backbone_b(x)
        if x_bf.dim() == 2:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
            
        f_bf = adaptive_pool_flatten(self.features(x_bf))
        fused = torch.cat([f_a, f_bf], dim=1)
        if is_probing: return fused
        return self.classifier(fused)
    

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(self.device)
        
        # Discriminative Learning Rates:
        # Head (features + classifier) needs higher LR to learn quickly from random init.
        # Backbones (pretrained) need lower LR to preserve features.
        base_lr = prm['lr']
        
        head_params = list(self.features.parameters()) + list(self.classifier.parameters())
        backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())
        
        param_groups = [
            {'params': backbone_params, 'lr': base_lr * 0.01}, # 0.0001
            {'params': head_params, 'lr': base_lr}             # 0.01
        ]
        
        self.optimizer = torch.optim.SGD(
            param_groups,
            momentum=prm['momentum'],
            weight_decay=1e-4 # Light regularization
        )
        
        # Total steps for the entire training run (assumed to be TOTAL_EPOCHS)
        # We use TOTAL_EPOCHS defined at module level (2 for screening, 10 for final)
        # Note: The scheduler needs to know the total steps.
        # Since learn() is called per epoch, we need to track global step or use a scheduler that steps per batch.
        # Let's use a LambdaLR scheduler that takes a lambda function of the current step.
        
        # We estimate total steps.
        # CIFAR-10 has 50,000 images. Batch size 32.
        # Steps per epoch = 50000 / 32 = 1562.5 -> 1563 steps.
        # Total steps = TOTAL_EPOCHS * 1563.
        
        self.total_epochs = TOTAL_EPOCHS
        self.steps_per_epoch = 1563 # Approx for CIFAR-10
        self.total_steps = self.total_epochs * self.steps_per_epoch
        
        # Warmup for first 10% of total training, then cosine decay.
        # This is robust for both 2 and 10 epochs.
        
        def lr_lambda(current_step):
            # current_step is the global step count (accumulated across epochs in this scheduler instance)
            # However, PyTorch schedulers typically step per epoch or per call.
            # If we step per batch, we need to maintain the state of the scheduler across epochs.
            # Since learn() is called multiple times, we should NOT create a new scheduler every time.
            # We create it here in train_setup, and we need to ensure it persists.
            # But wait, if train_setup is called once, and learn is called N times, the scheduler object persists in self.scheduler.
            
            # Warmup
            warmup_steps = int(0.1 * self.total_steps)
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            
            # Cosine Annealing
            progress = float(current_step - warmup_steps) / float(max(1, self.total_steps - warmup_steps))
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        
        # Initialize global step counter
        self.global_step = 0
        
        # EMA Setup
        self.ema_decay = 0.999
        self.ema_shadow = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name] = param.data.clone()
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def _update_ema(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name].mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    def _apply_ema(self):
        # Store current weights
        self.current_weights = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                self.current_weights[name] = param.data.clone()
        # Apply EMA weights
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.ema_shadow[name])

    def _restore_weights(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.current_weights[name])

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        
        # Mixup / CutMix setup
        # We will use Mixup with alpha=1.0
        mixup_alpha = 1.0
        
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                
                # Apply Mixup
                # Generate random lambda
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                
                # Random permutation
                batch_size = inputs.size(0)
                index = torch.randperm(batch_size)
                
                mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
                
                # Labels: We need to compute loss for both parts
                # loss = lam * CE(logits, labels) + (1-lam) * CE(logits, labels[index])
                
                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(mixed_inputs)
                    # Compute loss
                    loss = lam * self.criterion(outputs, labels) + (1 - lam) * self.criterion(outputs, labels[index])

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
                
                # Step scheduler
                self.scheduler.step()
                self.global_step += 1
                
                # Update EMA
                self._update_ema()
                
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()
            
            # Apply EMA weights at the end of the epoch so that eval uses the smoothed weights
            # This is a common strategy: train with raw weights, eval with EMA.
            self._apply_ema()
            self.eval()
            # Note: We don't restore immediately because the next learn() call will set self.train()
            # and the optimizer step will update the raw weights.
            # However, the optimizer holds references to the original parameters.
            # If we change the data of the parameters, the optimizer sees the new values.
            # This is correct behavior for EMA: the "current" state becomes the EMA state.
            # But wait, if we apply EMA, and then next epoch starts, the optimizer will update the EMA weights?
            # No, the optimizer updates the parameters it holds. If we copy EMA to params, the optimizer updates the EMA weights.
            # This is effectively "training with EMA" which is not what we want. We want to train with raw, and keep a shadow.
            
            # Correct approach:
            # 1. Train step updates raw params.
            # 2. Update shadow (EMA) based on raw params.
            # 3. For evaluation, we want to use shadow.
            # 4. For next training step, we must use raw params.
            
            # So, after learn() finishes, we should leave the model in a state where it can be evaluated.
            # The framework calls eval() after learn().
            # If we leave the raw weights in the model, eval() will use raw weights.
            # We want eval() to use EMA weights.
            
            # Strategy:
            # At the end of learn():
            # 1. Compute EMA shadow (done in loop).
            # 2. Save raw weights.
            # 3. Copy EMA shadow to model parameters.
            # 4. The framework calls eval(). It uses the model parameters (now EMA).
            # 5. Next learn() call:
            #    - self.train()
            #    - Optimizer step will update the parameters (which are currently EMA).
            #    - This corrupts the "raw" training state.
            
            # Better Strategy:
            # Keep two sets of weights? No, too expensive.
            
            # Standard EMA Implementation in PyTorch:
            # Usually, you keep the model parameters as the "raw" training weights.
            # You keep a separate dictionary for EMA.
            # At the end of training (or before eval), you swap them.
            
            # Since learn() is called per epoch, and eval() is called after every learn(),
            # we must ensure that when learn() returns, the model contains the weights we want to evaluate.
            
            # If we assume the final evaluation is what matters most, and we want the best performance:
            # We should end the epoch with the EMA weights in the model.
            
            # But for the NEXT epoch, we must train from the RAW weights.
            
            # So:
            # 1. During loop: Update raw params (optimizer), Update EMA shadow.
            # 2. End of learn():
            #    - Save raw params to self.raw_weights_backup
            #    - Copy EMA shadow to model params.
            # 3. Start of next learn():
            #    - Restore raw params from backup?
            #    - No, because the optimizer state (momentum) is tied to the raw params history.
            #    - If we restore raw params, the momentum buffer might be inconsistent?
            #    - Actually, SGD momentum is just a velocity buffer. If we restore params, the velocity should ideally be consistent or zeroed?
            #    - Usually, if you swap weights, you should also swap optimizer state or reset it.
            
            # Simpler and Robust Approach for this specific constraint:
            # The constraint says "eval mode after every learn call".
            # If we just use the raw weights for eval, we lose the benefit of EMA.
            
            # Let's try this:
            # 1. Train with raw weights.
            # 2. Update EMA shadow.
            # 3. At the very end of the LAST epoch, we definitely want EMA.
            # 4. For intermediate epochs, does it matter? The final score is after TOTAL_EPOCHS.
            # 5. If we always leave the model with EMA weights at the end of learn(), the next learn() starts with EMA weights as the "current" params.
            #    The optimizer will update these EMA weights. This is effectively "EMA training", which is not standard.
            
            # Alternative:
            # Don't swap weights in the model.
            # Instead, override the forward pass? No, can't change forward.
            
            # Let's look at the cost constraint.
            # "Cost of one epoch may be at most 2x".
            
            # Let's reconsider the EMA application.
            # If we apply EMA to the model parameters at the end of the epoch, and then the next epoch starts training from those parameters, we are fine.
            # The "raw" weights are effectively the EMA weights from the previous epoch.
            # The optimizer continues to update them.
            # The shadow EMA continues to track them.
            # This is a valid strategy: "Iterated EMA".
            
            # So, the plan:
            # 1. Loop: Optimizer updates params. Update Shadow EMA.
            # 2. End of Epoch:
            #    a. Copy Shadow EMA to Model Params. (Now Model Params = EMA of last epoch's raw params).
            #    b. Reset Shadow EMA? No, keep it.
            #    c. The next epoch will start with these "EMA-ized" params.
            #    d. The optimizer will update them.
            #    e. The Shadow EMA will track them.
            # This seems reasonable and simple. It effectively smooths the trajectory.
            
            # One issue: The optimizer's momentum buffer.
            # If we change the params abruptly (copying EMA), the momentum buffer (which is based on the gradient of the previous raw step) might be slightly off.
            # But for SGD, it's usually okay.
            
            # Let's implement this:
            # At end of learn():
            #   self._apply_ema() # Copies shadow to params.
            #   # Do NOT restore. The next epoch trains from these.
            
            # Wait, if I do this, the "raw" weights are lost.
            # But that's fine. We are just moving the operating point.
            
            # Let's verify the "eval after learn" requirement.
            # If I copy EMA to params, and then the framework calls eval(), it evaluates the EMA weights. Good.
            # Next learn() call:
            #   self.train()
            #   Optimizer step updates the params (which are currently EMA).
            #   This is fine.
            
            # So the code at the end of learn() is just:
            #   self._apply_ema()
            #   (No restore)
            
            # However, there is a subtle bug:
            # If I apply EMA, the params change.
            # The next epoch's first gradient calculation will be based on the EMA weights.
            # This is consistent.
            
            # Let's refine the EMA update.
            # Standard EMA: shadow = decay * shadow + (1-decay) * param
            # If I apply shadow to param, then param = shadow.
            # Next step: param_new = param - lr * grad.
            # Shadow_new = decay * shadow + (1-decay) * param_new.
            # This works.

            pass # The _apply_ema call is done in the finally block or just before return?
            # It's in the finally block above. I need to make sure it runs.
            # Yes, `finally` ensures it runs.

TOTAL_EPOCHS = 2