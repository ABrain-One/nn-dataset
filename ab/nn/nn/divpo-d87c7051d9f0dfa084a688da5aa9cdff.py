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
        self.init_weights = prm.get('init_weights', False)

        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.first_relu = nn.ReLU(inplace=True)
        self.feature_extractor = nn.Sequential(
            self._make_layer(ConvBlock, 32, 64, kernel_size=3, padding=1, stride=2),
            self._make_layer(ConvBlock, 64, 128, kernel_size=3, padding=1, stride=2),
            self._make_layer(ConvBlock, 128, 256, kernel_size=3, padding=1, stride=2),
            ConvBlock(256, 256, kernel_size=3, padding=1) if self.dropout_rate > 0 else nn.Identity()
        )
        self.final_bn = nn.BatchNorm2d(256)
        self.final_relu = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(256, self.num_classes)
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)
        if self.init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = self.stem_bn(self.stem(x))
        x = self.first_relu(x)
        x = self.feature_extractor(x)
        x = self.final_bn(x)
        x = self.final_relu(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))[:, :, 0, 0]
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

    def _make_layer(self, block, in_channels, out_channels, kernel_size, padding, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(block(out_channels, out_channels, kernel_size, padding))
        return nn.Sequential(*layers)

    class _SubModule(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, padding):
            super(Net._SubModule, self).__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
            self.bn = nn.BatchNorm2d(out_channels)

        def forward(self, x):
            return self.bn(self.conv(x))

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))