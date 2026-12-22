import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (batch, channels, height, width)
        num_classes = int(out_shape[0])  # number of target classes
        
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.encoder = nn.Sequential(
            nn.MaxPool2d(2),  # 16x16
            self._make_layer(ConvBlock, 32, 64, 1, 3),  # 64x16x16
            nn.MaxPool2d(2),  # 8x8
            self._make_layer(ConvBlock, 64, 128, 1, 3),  # 128x8x8
            nn.MaxPool2d(2),  # 4x4
        )
        self.classifier = nn.Linear(128 * 4 * 4, num_classes)

    def _make_layer(self, block, in_channels, out_channels, blocks, kernel_size):
        layers = []
        layers.append(block(in_channels, out_channels, kernel_size))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, kernel_size))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem_bn(self.stem(x))
        x = self.encoder(x)
        x = nn.AdaptiveAvgPool2d((4, 4))(x)
        x = x.view(x.size(0), -1)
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

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))