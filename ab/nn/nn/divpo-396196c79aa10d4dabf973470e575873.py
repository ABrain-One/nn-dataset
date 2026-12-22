import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # ... (complete implementation)
    def forward(self, x):
        # ...
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            Block(64, 64),
            Block(64, 64),
            # Make the model more diverse: consider block types (depthwise, se, squeeze)
            # Try blocks that repeat channels: 'c' (e.g., |128c2c2|; 128*2->128+64)
            # Make blocks 'm' (1x1, 3x3, skip): |128m2m2|
            Block(64, 64),
            # *NEW: group blocks into 2 or 3-chain chains (like 128a32a64a)
            # Create 2-chain chains with |128a24a64a24a64a| |128a48a64a48a64a|
            # *2-chain chains should be 1st 3-4 blocks!
            # Try *2-3-chain chains (128a24a64a24a64a32a16) for high-res
            # Only 128a48a64a48a64a32a16 (2nd best) after *1st 2-3-chain chains
            # -128/2=64, -24/2=12, -64/2=32, -48/2=24, -64/2=32, -16/2=8
            # 128->24+64, 128->48+64, 64->32+64
            # 128a24a64a24a64a32a16
        )
        # ... rest of the feature extractor ...
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))  # average pool
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()