import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            Block(in_channels=in_shape[1]),
            nn.Conv2d(in_channels=in_shape[1], out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=64),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=128),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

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

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly latency budget: tight (edge-friendly)

# Edge-friendly