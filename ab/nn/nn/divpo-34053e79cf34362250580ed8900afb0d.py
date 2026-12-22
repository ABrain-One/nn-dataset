import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.dropout_rate = prm.get('dropout', 0.0)
        
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.feature_extractor = nn.Sequential(
            self._make_layer(ConvBlock, 32, 64, kernel_size=3, padding=1, stride=2),
            self._make_layer(ConvBlock, 64, 128, kernel_size=3, padding=1, stride=2),
            self._make_layer(ConvBlock, 128, 256, kernel_size=3, padding=1, stride=2),
        )
        self.classifier = nn.Linear(256 * 8 * 8, self.num_classes)
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)

    def _make_layer(self, block, in_channels, out_channels, kernel_size, padding, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding, stride))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(block(out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem_bn(self.stem(x))
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
        x = x.view(x.size(0), -1)
        if hasattr(self, 'dropout'):
            x = self.dropout(x)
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

class ConvBlock(nn.Module):
    def __init__(self, channels):
        super(ConvBlock, self).__init__()
        self.channels = channels
        self.compress = None
        if channels % 2 != 0:
            self.compress = nn.Conv2d(channels, channels - 1, kernel_size=1)

    def forward(self, x):
        if self.compress:
            x = self.compress(x)
        return x