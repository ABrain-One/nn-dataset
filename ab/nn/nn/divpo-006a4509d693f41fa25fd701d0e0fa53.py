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
        
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU(inplace=True)
        
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 32, 64, kernel_size=3, padding=1, momentum=prm.get('momentum', 0.9), lr=prm.get('lr', 0.01)),  # type: ignore
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 64, 128, kernel_size=3, padding=1, momentum=prm.get('momentum', 0.9), lr=prm.get('lr', 0.01)),  # type: ignore
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 128, 256, kernel_size=3, padding=1, momentum=prm.get('momentum', 0.9), lr=prm.get('lr', 0.01)),  # type: ignore
        )
        
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

    def _make_layer(self, block: nn.Module, in_channels: int, out_channels: int, kernel_size: int, padding: int, momentum: float, lr: float) -> nn.Sequential:
        layers = []
        layers.append(block(in_channels, out_channels, kernel_size, padding, momentum=momentum, lr=lr))  # type: ignore
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_relu(self.stem_bn(self.stem(x)))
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int, momentum: float, lr: float) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding, bias=False)
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        self.bn = nn.BatchNorm2d(out_channels, momentum=momentum)
        self.lr = lr
        self.momentum = momentum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.relu(self.bn(self.conv(x)), inplace=True)