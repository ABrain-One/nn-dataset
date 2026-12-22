import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (batch, channels, height, width) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(3, stride=2, padding=1),
            self._make_layer(ConvBlock, 64, 64, 3, padding=1, dropout=prm.get('dropout', 0.0)),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 64, 128, 3, padding=1, dropout=prm.get('dropout', 0.0)),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 128, 256, 3, padding=1, dropout=prm.get('dropout', 0.0)),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 256, 512, 3, padding=1, dropout=prm.get('dropout', 0.0)),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(512 * 8 * 8, num_classes)
        self.dropout = nn.Dropout(prm.get('dropout', 0.0)) if prm.get('dropout', 0.0) > 0.0 else nn.Identity()
        self.weight_decay = prm.get('weight_decay', 0.0)

    def _make_layer(self, block, in_channels, out_channels, kernel_size, padding, dropout=0.0):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(block(out_channels, dropout=dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
        x = x.view(x.size(0), 512 * 8 * 8)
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
            weight_decay=self.weight_decay,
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
    def __init__(self, channels, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x):
        return self.dropout(x)