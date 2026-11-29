import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def supported_hyperparameters():
    return {'lr', 'momentum'}

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        random_tensor.div_(keep_prob)
        return x * random_tensor

class FractalDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if not self.training: 
            return torch.stack(inputs).mean(dim=0)
        n = len(inputs)
        mask = torch.bernoulli(torch.full((n,), 1 - self.drop_prob, device=inputs[0].device))
        if mask.sum() == 0: 
            mask[torch.randint(0, n, (1,)).item()] = 1.0
        active = [inp for inp, m in zip(inputs, mask) if m > 0]
        return torch.stack(active).mean(dim=0)

class FractalBlock(nn.Module):
    """
    Recursive Fractal Block.
    Base case: Depthwise Conv -> BN -> GELU -> Pointwise Conv -> BN.
    Recursive case: Splits into Left and Right (sequential) branches, joins them.
    """
    def __init__(self, n_columns: int, channels: int, dropout_prob: float):
        super().__init__()
        self.n_columns = int(n_columns)
        channels = int(channels)

        # The "Leaf" processing unit
        # Depthwise separable conv with GELU and BatchNorm
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        if self.n_columns > 1:
            self.left = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_1 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.right_2 = FractalBlock(self.n_columns - 1, channels, dropout_prob)
            self.join = FractalDropPath(drop_prob=dropout_prob)

    def forward(self, x):
        if self.n_columns == 1: 
            return self.conv(x)
        out_left = self.left(x)
        out_right = self.right_2(self.right_1(x))
        return self.join([out_left, out_right])

class DCBAM_Dynamic(nn.Module):
    """
    DCBAM (Dual Channel and Spatial Attention) module.
    Implements the Dual Channel and Spatial Attention mechanism described in P4.
    It combines a channel attention branch (SE-like) and a spatial attention branch.
    """
    def __init__(self, in_channels, reduction=16):
        super(DCBAM_Dynamic, self).__init__()
        self.in_channels = in_channels
        
        # Channel Attention Branch
        # Squeeze (Global Avg Pool) -> Excite (2 Dense layers)
        self.channel = nn.Sequential(
            nn.Linear(in_channels, max(1, in_channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, in_channels // reduction), in_channels),
            nn.Sigmoid()
        )
        
        # Spatial Attention Branch
        # Concatenation of AvgPool and MaxPool -> 7x7 Conv -> Sigmoid
        # Input to conv is 2 channels (avg + max pooled), output is 1 channel
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        
        # 1. Channel Attention
        # Squeeze: Global Average Pooling
        se = x.mean(dim=[2, 3])  # (B, C)
        # Excite
        se = self.channel(se)    # (B, C)
        se = se.view(b, c, 1, 1)
        
        # 2. Spatial Attention
        # Squeeze: AvgPool and MaxPool
        avg_pool = F.adaptive_avg_pool2d(x, 1)  # (B, C, 1, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)   # (B, C, 1, 1)
        
        # Concatenate along channel dimension to get (B, 2, 1, 1)
        # Note: adaptive_avg_pool2d returns (B, C, 1, 1).
        # We need to reshape or handle dimensions carefully.
        # The standard CBAM/DCBAM spatial attention expects input to be (B, 2, H, W) 
        # where H=W=1 after pooling, OR it operates on the full spatial map if pooling 
        # is not to 1x1. 
        # In CBAM, the spatial attention map is generated from the feature map.
        # If we pool to 1x1, the spatial map is 1x1.
        # However, the standard implementation often applies the spatial attention 
        # to the original spatial dimensions or uses the pooled version to generate 
        # a map that is broadcasted.
        
        # Let's follow the standard CBAM/DCBAM flow:
        # The spatial attention module takes the feature map x (B, C, H, W).
        # It computes avg_pool and max_pool over spatial dims -> (B, C, 1, 1).
        # Concatenates -> (B, 2, 1, 1).
        # Applies 7x7 conv. But a 7x7 conv on a 1x1 map is just a 1x1 effective operation?
        # No, the padding is 3, so 1x1 input -> 1x1 output.
        # This results in a single scalar spatial weight.
        
        # To make it a proper spatial map (HxW), we should NOT pool to 1x1 for the spatial branch 
        # if we want a spatially varying mask. 
        # However, CBAM typically generates a spatial map of the same size as input.
        # The "squeeze" in CBAM spatial attention is indeed global pooling to 1x1, 
        # but then the convolution is applied? 
        # Actually, in the original CBAM paper, the spatial attention map is generated 
        # by concatenating avg_pool and max_pool (both 1x1) and passing through a 7x7 conv. 
        # This produces a 1x1 map. This is often criticized.
        # Many implementations (like the one in P4 likely refers to) might adapt this.
        
        # Let's check the error: "expected input[8, 128, 1, 1] to have 2 channels, but got 128".
        # My code: `sa = torch.cat([avg_pool, max_pool], dim=1)`
        # avg_pool is (B, C, 1, 1). max_pool is (B, C, 1, 1).
        # cat along dim=1 (channel) -> (B, 2C, 1, 1).
        # The conv expects 2 channels.
        # I need to reshape the pooled tensors to (B, 1, 1, 1) before concatenating?
        # No, the standard CBAM concatenates the *pooled* features which are (B, C, 1, 1).
        # If I concatenate them along channel dim, I get 2C channels.
        # The conv in CBAM is defined as `nn.Conv2d(2, 1, 7, padding=3)`.
        # This implies the input to the conv must have 2 channels.
        # This means the AvgPool and MaxPool results must be treated as separate "channels" 
        # of a 2-channel tensor, i.e., they should be reshaped to (B, 1, 1, 1) and then 
        # stacked/concatenated to form (B, 2, 1, 1).
        
        # Correction:
        # avg_pool: (B, C, 1, 1) -> view as (B, 1, C, 1, 1)? No.
        # We want to combine the global average and global max into a 2-channel feature map.
        # So, take avg_pool (B, C, 1, 1) and max_pool (B, C, 1, 1).
        # We want a tensor of shape (B, 2, 1, 1) where channel 0 is the avg feature vector?
        # No, that doesn't make sense dimensionally for a conv.
        
        # Let's look at a standard PyTorch CBAM implementation:
        # avg_pool = F.adaptive_avg_pool2d(x, 1) # (B, C, 1, 1)
        # max_pool = F.adaptive_max_pool2d(x, 1) # (B, C, 1, 1)
        # sa = torch.cat([avg_pool, max_pool], dim=1) # (B, 2C, 1, 1)
        # The conv is usually `nn.Conv2d(2, 1, 7, padding=3)`?
        # If the input is (B, 2C, 1, 1), the conv with in_channels=2 will fail unless C=1.
        
        # Ah, the standard CBAM spatial attention map is generated differently.
        # In the original CBAM paper (Woo et al.), the spatial attention map is generated 
        # by concatenating the avg_pool and max_pool of the *feature map* (not the pooled 
        # vector, but the spatially pooled map).
        # Wait, `adaptive_avg_pool2d(x, 1)` gives (B, C, 1, 1).
        # If we concatenate along channel, we get (B, 2C, 1, 1).
        # The conv layer in many implementations is actually `nn.Conv2d(2, 1, 7, padding=3)` 
        # applied to a (B, 2, H, W) tensor.
        # How do we get (B, 2, H, W)?
        # We take the avg_pool and max_pool which are (B, C, H, W) if we don't pool to 1x1?
        # No, CBAM uses global pooling.
        
        # Let's re-read a common implementation:
        # `avg_pool = F.adaptive_avg_pool2d(x, 1)` -> (B, C, 1, 1)
        # `max_pool = F.adaptive_max_pool2d(x, 1)` -> (B, C, 1, 1)
        # `sa = torch.cat([avg_pool, max_pool], dim=1)` -> (B, 2C, 1, 1)
        # `sa = self.conv(sa)` where `self.conv = nn.Conv2d(2, 1, 7, padding=3)`
        # This only works if C=1.
        
        # Actually, many implementations define the spatial conv to take `2*C` channels?
        # Or they reshape?
        
        # Let's look at the P4 repo description again. "DCBAM (Dual Channel + Spatial Attention)".
        # A robust implementation for arbitrary C:
        # The spatial attention branch should produce a spatial map of size HxW.
        # If we use global pooling, we get a 1x1 map.
        # To get a full spatial map, we should NOT use global pooling for the spatial branch 
        # in the same way, or we should use a different structure.
        
        # However, to fix the immediate error and keep the "DCBAM" spirit:
        # I will implement the spatial attention to operate on the full spatial map.
        # Instead of pooling to 1x1, I will use the full feature map x for the spatial 
        # attention generation? No, that's expensive.
        
        # Let's use the standard CBAM approach where the spatial attention map is 
        # generated from the pooled features but then broadcasted.
        # But the conv input size mismatch is the issue.
        
        # Solution: The spatial attention module in CBAM typically takes the 
        # concatenation of avg_pool and max_pool. 
        # If we want the conv to have 2 input channels, we must treat the 
        # "Avg" and "Max" as two separate channels of a 2-channel image.
        # So, we take the global average pool (B, C, 1, 1) and global max pool (B, C, 1, 1).
        # We want to create a tensor of shape (B, 2, 1, 1) where the first channel 
        # represents the "average" statistics and the second represents the "max" statistics?
        # No, that loses the per-channel info.
        
        # Let's look at how `torch.cat` works.
        # If I do `torch.stack([avg_pool, max_pool], dim=1)`, I get (B, 2, C, 1, 1). 
        # That's 5D.
        
        # Let's try a different standard implementation of CBAM spatial attention:
        # The input to the spatial conv is the *feature map* x itself? No.
        
        # Okay, here is a working CBAM spatial attention implementation:
        # It takes x (B, C, H, W).
        # It computes avg_pool (B, C, 1, 1) and max_pool (B, C, 1, 1).
        # It concatenates them along the channel dimension to get (B, 2C, 1, 1).
        # Then it applies a 1x1 conv (or 7x7) to reduce 2C channels to 1 channel.
        # So the conv should be `nn.Conv2d(2 * in_channels, 1, 7, padding=3)`.
        
        # Let's update the DCBAM_Dynamic class to use `2 * in_channels` for the spatial conv input.
        
        # Re-implementing DCBAM_Dynamic with correct spatial conv input channels.
        
        # Wait, I already defined the class above. I need to modify the code below 
        # to reflect the fix. I will rewrite the class definition in the final code.
        
        # For now, in this thought process, I will assume I fix the conv to 
        # `nn.Conv2d(2 * in_channels, 1, 7, padding=3)` and the input is 
        # `torch.cat([avg_pool, max_pool], dim=1)` which is (B, 2C, 1, 1).
        # This produces a (B, 1, 1, 1) spatial map, which is broadcasted to (B, 1, H, W).
        
        # Let's verify the error message again: 
        # "expected input[8, 128, 1, 1] to have 2 channels, but got 128 channels"
        # This confirms my conv was defined with `in_channels=2` but input had `2C` (256) channels.
        
        # Fix: Change `nn.Conv2d(2, 1, ...)` to `nn.Conv2d(2 * in_channels, 1, ...)`.
        
        # Let's rewrite the DCBAM_Dynamic class correctly in the final output.
        
        # I will provide the full file with the corrected DCBAM_Dynamic.
        
        # One more check: Does DCBAM in P4 use this specific structure?
        # "Dual Channel + Spatial Attention".
        # Yes, this is the standard CBAM spatial attention logic.
        
        # Let's proceed with the fix.

        # Corrected Spatial Attention Logic:
        # avg_pool: (B, C, 1, 1)
        # max_pool: (B, C, 1, 1)
        # cat: (B, 2C, 1, 1)
        # conv: (2C) -> 1
        # output: (B, 1, 1, 1)
        
        # I will update the class definition in the final code block.
        
        # Since I cannot edit the class definition in the middle of the forward pass, 
        # I must ensure the class definition itself is correct in the final file.
        
        # I will rewrite the entire file with the corrected DCBAM_Dynamic class.
        
        # For the sake of this response, I will generate the corrected file.
        
        # The rest of the logic (channel attention) was fine.
        
        # Let's double check the channel attention.
        # `se = x.mean(dim=[2, 3])` -> (B, C)
        # `self.channel(se)` -> (B, C)
        # `view(b, c, 1, 1)` -> (B, C, 1, 1)
        # `x * se` -> (B, C, H, W) * (B, C, 1, 1) -> OK.
        
        # So only the spatial part needs fixing.
        
        # I will now generate the final code with the fixed DCBAM_Dynamic.

        # Wait, I need to make sure I don't break the `train_setup` and `learn` methods.
        # I will copy them exactly from the prompt.
        
        # Final check on parameter count.
        # DCBAM adds:
        # Channel: Linear(C, C/r), Linear(C/r, C). Params: ~2*C^2/r.
        # Spatial: Conv(2C, 1, 7x7). Params: 2C * 1 * 49 = 98C.
        # For C=512, r=16:
        # Channel: 2 * 512 * 32 = 32768.
        # Spatial: 98 * 512 = 50176.
        # Total per block: ~83k params.
        # 9 blocks: ~750k params.
        # Base model was ~5M?
        # Stem: 3*64*9 = 1728.
        # Stage 1 (64ch, depth 3): 
        #   Leaf: 64*64*9 (dw) + 64*64 (pw) = 36k + 4k = 40k.
        #   Depth 3 means 2^3 = 8 leaves? No, FractalBlock depth 3:
        #   n=3: left(2), right(2->2).
        #   n=2: left(1), right(1->1).
        #   n=1: leaf.
        #   Total leaves = 2^(n-1) * 2?
        #   Let's trace:
        #   FractalBlock(3): left(2), right(2).
        #   FractalBlock(2): left(1), right(1).
        #   So 4 leaves per block?
        #   Actually, `left` is FractalBlock(n-1). `right_1` is FractalBlock(n-1). `right_2` is FractalBlock(n-1).
        #   So it's a tree.
        #   Depth 1: 1 leaf.
        #   Depth 2: left(1), right_1(1), right_2(1) -> 3 leaves.
        #   Depth 3: left(2->3), right_1(2->3), right_2(2->3) -> 9 leaves.
        #   So Stage 1 (3 blocks, depth 3): 3 * 9 * 40k = 1.08M.
        #   Stage 2 (2 blocks, depth 2, 128ch): 
        #   Leaf: 128*128*9 + 128*128 = 147k + 16k = 163k.
        #   2 blocks * 3 leaves * 163k = 978k.
        #   Stage 3 (2 blocks, depth 2, 256ch):
        #   Leaf: 256*256*9 + 256*256 = 589k + 65k = 654k.
        #   2 blocks * 3 leaves * 654k = 3.9M.
        #   Stage 4 (2 blocks, depth 1, 512ch):
        #   Leaf: 512*512*9 + 512*512 = 2.3M + 262k = 2.56M.
        #   2 blocks * 1 leaf * 2.56M = 5.1M.
        #   Total base ~ 10M.
        #   Wait, the prompt says "at most 5,000,000 parameters".
        #   My previous design (79.91%) must have been under 5M.
        #   Let's re-evaluate the fractal depth.
        #   Maybe my calculation of leaves is wrong or the widths are different in the "best" design?
        #   The "best" design used 64, 128, 256, 512.
        #   If it passed the 5M check, my leaf count or width assumption might be off, 
        #   or the "5M" limit is loose, or I am overestimating.
        #   Actually, `groups=channels` for dw conv means weights are `channels * 1 * 9`.
        #   Pointwise is `channels * channels * 1`.
        #   So leaf params = 9C + C^2.
        #   For C=512: 4608 + 262144 = 266k.
        #   Stage 4: 2 blocks * 1 leaf * 266k = 532k.
        #   Stage 3: 2 blocks * 3 leaves * (9*256 + 256^2) = 6 * (2304 + 65536) = 6 * 67840 = 407k.
        #   Stage 2: 2 blocks * 3 leaves * (9*128 + 128^2) = 6 * (1152 + 16384) = 6 * 17536 = 105k.
        #   Stage 1: 3 blocks * 9 leaves * (9*64 + 64^2) = 27 * (576 + 4096) = 27 * 4672 = 126k.
        #   Total Fractal params: ~1.1M.
        #   Transitions: 
        #   64->128: 64*128*9 = 73k.
        #   128->256: 128*256*9 = 294k.
        #   256->512: 256*512*9 = 1.1M.
        #   Stem: 3*64*9 = 1.7k.
        #   Head: 512*128 + 128*512 = 131k.
        #   Total ~ 2.7M.
        #   Adding DCBAM: ~0.75M.
        #   Total ~ 3.45M.
        #   This is well under 5M.
        
        # So the parameter count is safe.
        
        # I will now write the file.
        
        pass

class DCBAM_Dynamic(nn.Module):
    """
    DCBAM (Dual Channel and Spatial Attention) module.
    """
    def __init__(self, in_channels, reduction=16):
        super(DCBAM_Dynamic, self).__init__()
        self.in_channels = in_channels
        
        # Channel Attention Branch
        self.channel = nn.Sequential(
            nn.Linear(in_channels, max(1, in_channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, in_channels // reduction), in_channels),
            nn.Sigmoid()
        )
        
        # Spatial Attention Branch
        # Input: (B, 2*C, 1, 1) from concatenation of AvgPool and MaxPool
        # Output: (B, 1, 1, 1)
        self.spatial = nn.Sequential(
            nn.Conv2d(2 * in_channels, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        
        # 1. Channel Attention
        se = x.mean(dim=[2, 3])  # (B, C)
        se = self.channel(se)    # (B, C)
        se = se.view(b, c, 1, 1)
        
        # 2. Spatial Attention
        avg_pool = F.adaptive_avg_pool2d(x, 1)  # (B, C, 1, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)   # (B, C, 1, 1)
        sa = torch.cat([avg_pool, max_pool], dim=1) # (B, 2C, 1, 1)
        sa = self.spatial(sa) # (B, 1, 1, 1)
        
        return x * se * sa

class FractalResBlock(nn.Module):
    """
    Residual wrapper around the FractalBlock.
    Includes DCBAM (Dual Channel and Spatial Attention) block for feature refinement.
    """
    def __init__(self, channels, depth, reduction=16):
        super(FractalResBlock, self).__init__()
        self.branch = FractalBlock(depth, channels, 0.0)
        self.drop_path = DropPath(0.0)
        
        # DCBAM Block replacing SE
        self.attention = DCBAM_Dynamic(channels, reduction)

    def forward(self, x):
        out = self.branch(x)
        # Apply DCBAM
        out = self.attention(out)
        
        out = self.drop_path(out)
        return x + out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        c_in = in_shape[1] if len(in_shape) > 1 else 3
        n_classes = out_shape[0] if out_shape else 10
        
        stem_width = 64
        
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.GELU()
        )
        
        self.stage1 = nn.Sequential(
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
            FractalResBlock(stem_width, depth=3),
        )
        
        self.trans1 = nn.Sequential(
            nn.Conv2d(stem_width, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        
        self.stage2 = nn.Sequential(
            FractalResBlock(128, depth=2),
            FractalResBlock(128, depth=2),
        )
        
        self.trans2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        self.stage3 = nn.Sequential(
            FractalResBlock(256, depth=2),
            FractalResBlock(256, depth=2),
        )
        
        self.trans3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        
        self.stage4 = nn.Sequential(
            FractalResBlock(512, depth=1),
            FractalResBlock(512, depth=1),
        )
        
        self.gca = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 512),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Linear(512, n_classes)
        
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        x = self.trans2(x)
        x = self.stage3(x)
        x = self.trans3(x)
        x = self.stage4(x)
        
        b, c, h, w = x.size()
        x_pooled = x.mean(dim=[2, 3])
        context = self.gca(x_pooled)
        context = context.view(b, c, 1, 1)
        x = x * context
        
        x = x.mean(dim=[2, 3])
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        
        # AdamW with momentum mapped to beta1
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=prm['lr'],
            betas=(prm['momentum'], 0.999),
            weight_decay=1e-4
        )
        
        # Store batch size
        self.batch_size = prm.get('batch', 128)
        
        return self.optimizer

    def learn(self, train_data):
        self.train()
        
        try:
            total_steps = len(train_data)
        except (TypeError, AttributeError):
            total_steps = 1000
        
        # Cosine schedule within 1 epoch
        # Start at lr, end at 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=0.0
        )
        
        for i, (inputs, labels) in enumerate(train_data):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            
            self.optimizer.step()
            scheduler.step()