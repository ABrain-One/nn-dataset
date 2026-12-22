import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, n=3, (32, 16, 16), s=1, (1, 1, 1)
            # (out, mid, stride)
            # 3x [(32, 16, 1), (32, 16, 1), (32, 16, 1)]
            # 3x [(32, 16, 1), (16, 8, 1), (16, 8, 1)]
            # 3x [(16, 8, 1), (8, 4, 1), (8, 4, 1)]
            # 3x [(8, 4, 1), (4, 2, 1), (4, 2, 1)]
            # 3x [(4, 2, 1), (2, 1, 1), (2, 1, 1)]
            # 3x [(2, 1, 1), (1, 1, 1), (1, 1, 1)]
            # Final output channel: 1
            Block(32, 16, 1, 1, 1),
            Block(16, 8, 1, 1, 1),
            Block(8, 4, 1, 1, 1),
            Block(4, 2, 1, 1, 1),
            Block(2, 1, 1, 1, 1),
            Block(1, 1, 1, 1, 1),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(1 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = x.flatten(1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Edge-friendly parameters for performance tuning
params_count_limit = 500000
edge_friendly_params = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'dropout': 0.3
}