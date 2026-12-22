import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, stride=1, expansion=1),
            Block(32, 32, stride=2, expansion=1),
            Block(32, 64, stride=2, expansion=4)
        )

        self.blocks = nn.Sequential(
            Block(64, 64, stride=1, expansion=1),
            Block(64, 64, stride=1, expansion=1),
            Block(64, 96, stride=2, expansion=1),
            Block(96, 96, stride=1, expansion=1),
            Block(96, 96, stride=1, expansion=1),
            Block(96, 160, stride=2, expansion=1),
            Block(160, 160, stride=1, expansion=1),
            Block(160, 160, stride=1, expansion=1),
            Block(160, 320, stride=2, expansion=1),
            Block(320, 320, stride=1, expansion=1),
            Block(320, 320, stride=1, expansion=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(320, num_classes, kernel_size=1, bias=False)
        )

        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_classes, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pooling(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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

# 1st-layer hyper-param: 'out_channels': 32
# Possible values: [32, 64, 96, 160, 320]
# Drop-rate (if used): 0.01
# Select an option that includes a 4-stage reduction (e.g., 32->64->96->160->320).
# The selected option must use at least 3 distinct block sizes.
# Example (invalid): [32, 32, 32, 32] (all blocks are 1x1)
# Example (valid): [32, 64, 96, 160] (3 distinct block sizes: 1x1, 3x3, 5x5)
# Each block's expansion must be 1 or 4 (no 2x expansion).
# The block's input and output channels must match exactly (no 'skip' connections).
# The model's total parameters must be <= 500000.
# Use the above provided Block class for the bottleneck/expand logic.
# The first block must use the input channel count from in_shape[1] (3 for RGB).
# Edge-friendly latency is tight (maximum edge inference time <= 20ms).