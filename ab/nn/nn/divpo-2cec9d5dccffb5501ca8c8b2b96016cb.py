import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: str) -> None:
        super(Net, self).__init__()
        self.device = device
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.num_classes = out_shape[0]
        self._create_layers()

    def _create_layers(self):
        """
        Creates all the layers of the network.
        """
        in_channels = self.in_shape[1]
        self.feature_extractor = self._make_feature_extractor(in_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, self.num_classes)

        # Initialize weights
        nn.init.kaiming_normal_(self.classifier.weight, mode='fan_out', nonlinearity='relu')

        # Add dropout if specified in hyperparameters
        if 'dropout' in self.prm and 0 < self.prm['dropout'] < 1:
            self.dropout = nn.Dropout(self.prm['dropout'])
        else:
            self.dropout = None

    def _make_feature_extractor(self, in_channels: int) -> nn.Sequential:
        """
        Constructs the feature extraction part of the network.

        :param in_channels: Number of input channels
        :return: A sequential container of convolutional and batch normalization layers
        """
        layers = []
        # First convolution layer
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]
        # Max pooling layer
        layers += [nn.MaxPool2d(2, 2)]
        # First block
        layers += [
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        ]
        # Second block
        layers += [
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
        ]
        # Adding the Residual block
        layers += [Block(32, 64, stride=2)]

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        :param x: Input tensor of shape (N, C, H, W)
        :return: Output logits of shape (N, num_classes)
        """
        x = self.feature_extractor(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x

    def train_setup(self, prm: dict) -> None:
        """
        Initializes the network for training.

        :param prm: Dictionary containing hyperparameters
        """
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        """
        Trains the network on the provided data.

        :param train_data: DataLoader containing the training data
        """
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()