import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Auto-generated single-layer block
class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

# Design criteria: Keep parameters below 500000, optimize for fast edge-friendly latency.
# Design principle: Focus on reducing spatial dimensions to enable efficient processing.
# Example pattern: introduce strided convolutions and bottleneck structures.

# Auto-generated design constraints and guidelines:
# - Use standard layers only (no APoIs, attention mechanisms).
# - Target edge-friendly latency.
# - Optimize for parameters below 500000.
# - Prefer reducing spatial dimensions to 16x16 or lower (e.g., 8x8 after block).
# - Consider using strided convolutions (e.g., 2x2 with stride=2) and pooling to reduce spatial size.
# - Consider using bottleneck structures (e.g., residual blocks with 1x1 convolutions).

# Derive design based on above guidelines and constraints.
# Analyze the CIFAR-10 dataset and choose an appropriate starting point for the first conv layer.
# Design the complete network such that the total parameter count is below 500000.
# Ensure that the maximum spatial dimensions are 32x32 or smaller after the first convolution.

# Generate the complete network definition based on the analysis and design guidelines.
# The auto-generated Block class will be used to create the feature extractor.
# The in_shape passed to the model will be either (3, 32, 32) or (3) depending on the input form.
# You must use the provided in_shape to derive the correct input channels for the first conv layer.

# This is the only code that will be generated or provided in the assistant's response.