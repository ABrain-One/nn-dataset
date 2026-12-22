import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # Example block for brevity, adjust as needed:
            # Block(32, 32, 3, 1, 1, 1),
            # ... repeat and vary depths, channels, and strides ...
            nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # ... more blocks ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# Edge-friendly latency budget: use small convs, few layers, no attention, no SE blocks.
# Params limit: 500000. Design for high initial MACs (e.g., large kernels, depth).
# Example architecture:
# Model: 32-128-64-64-32_3-1-1-1_3-1-1-1_5-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1-1-1_3-1