import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1] if in_shape has 4 dimensions else in_shape[0]
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(3, stride=2, padding=1),
            self._make_layer(ConvBlock, 64, 64, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 64, 128, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 128, 256, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 256, 512, 3, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(2, padding=1),
        )
        self.classifier = nn.Linear(512 * 8 * 8, num_classes)

    def _make_layer(self, block, in_channels, out_channels, kernels_per_block, momentum):
        layers = []
        for _ in range(kernels_per_block):
            layers.append(block(in_channels, out_channels, momentum))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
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
    def __init__(self, in_channels, out_channels, momentum):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels, momentum=momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)