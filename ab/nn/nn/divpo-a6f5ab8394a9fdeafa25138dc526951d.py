import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 32, 64, 1, 1),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 64, 128, 1, 1),
            nn.MaxPool2d(2),
            self._make_layer(ConvBlock, 128, 256, 1, 1),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

    def _make_layer(self, block, in_channels, out_channels, groups, padding):
        layers = []
        layers.append(ConvBlock(in_channels, out_channels, groups=groups, padding=padding))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
        x = x.view(x.size(0), -1, 8, 8)
        x = self.classifier(x.view(x.size(0), -1))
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
    def __init__(self, in_channels, out_channels, groups=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=padding, groups=groups, bias=False)
        self.padding = padding
        self.groups = groups
        self.weight_shape = self.conv.weight.data.shape

    def forward(self, x):
        if self.groups > 1:
            x = self._group_conv(x)
        else:
            x = self.conv(x)
        return x

    def _group_conv(self, x):
        _, _, h, w = x.shape
        x = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode='reflect')
        x = x.view(-1, self.groups, self.weight_shape[1], h, w, self.weight_shape[2], self.weight_shape[3])
        x = x.sum(dim=2)
        return x