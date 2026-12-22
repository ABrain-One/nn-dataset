import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # ... rest of the feature extractor ...
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        # Forward pass
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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

    def _build_block(self, in_channels, out_channels):
        return Block(in_channels, out_channels)

    def _make_layers(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        layers.append(self._build_block(in_channels, out_channels))
        for _ in range(1, num_blocks):
            layers.append(self._build_block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _build_conv_bn_act(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _build_stem(self, in_channels, out_channels):
        return nn.Sequential(
            self._build_conv_bn_act(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            self._build_conv_bn_act(out_channels, out_channels, kernel_size=3, padding=1, stride=1)
        )

    def _build_layer(self, in_channels, out_channels, num_blocks, stride):
        return nn.Sequential(
            self._build_conv_bn_act(in_channels, out_channels, kernel_size=3, padding=1, stride=stride),
            self._make_layers(out_channels, out_channels, num_blocks, stride)
        )

    def _build_layers(self, in_channels, out_channels, num_blocks, strides):
        layers = []
        for i, stride in enumerate(strides):
            layers.append(self._build_layer(in_channels, out_channels, num_blocks[i], stride))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _build_layers_dense(self, in_channels, out_channels, num_blocks, strides):
        layers = []
        for i, stride in enumerate(strides):
            layers.append(self._build_layer(in_channels, out_channels, num_blocks[i], stride))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _build_pool(self, in_channels, out_channels):
        return nn.AdaptiveAvgPool2d((1, 1))

    def _build_classifier(self, in_channels, num_classes):
        return nn.Sequential(
            nn.Linear(in_channels, num_classes),
        )

    def _build_net(self):
        # Build layers
        self.stem = self._build_stem(self.in_channels, self.stem_channels)
        self.features = self._build_layers_dense(self.stem_channels, self.block_channels, self.block_counts, self.strides)
        self.avgpool = self._build_pool(self.block_channels, self.block_channels)
        self.classifier = self._build_classifier(self.block_channels, self.num_classes)

        # Init weights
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

    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.stem_channels = 64
        self.block_channels = 64
        self.block_counts = [1, 1, 1, 1]
        self.strides = [1, 2, 2, 2]
        self.num_classes = out_shape[0]
        self._build_net()

    def forward(self, x):
        # Forward pass
        x = self.stem(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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