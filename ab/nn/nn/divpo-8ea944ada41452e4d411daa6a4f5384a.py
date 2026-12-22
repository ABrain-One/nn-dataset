import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # ... rest of the feature extractor ...
        self.classifier = nn.Linear(64, num_classes)

        self.blocks = nn.Sequential(
            Block(64, 64),
            Block(64, 64),
            Block(64, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # Forward pass
        x = self.stem(x)
        x = self.blocks(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return ['lr', 'momentum']

# Size: 10
# 0.027305432014465332 -> 64
# 64 -> 64
# 64 -> 64
# 64 -> 64
# 64

# Edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge-friendly edge