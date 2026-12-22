import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU(inplace=True)
        
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            self._make_layer(ConvBlock, 32, 64, 1, bn_affine=False, relu_slope=0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            self._make_layer(ConvBlock, 64, 128, 1, bn_affine=False, relu_slope=0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            self._make_layer(ConvBlock, 128, 256, 1, bn_affine=False, relu_slope=0.1),
        )
        
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _make_layer(self, block, in_channels, out_channels, blocks, bn_affine=True, relu_slope=0.0):
        layers = []
        layers.append(block(in_channels, out_channels, bn_affine=bn_affine, relu_slope=relu_slope))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, bn_affine=bn_affine, relu_slope=relu_slope))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem_relu(self.stem_bn(self.stem(x)))
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
        x = x.view(x.size(0), -1, 8, 8)
        x = self.classifier(x.contiguous().view(x.size(0), -1))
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
    def __init__(self, in_channels, out_channels, bn_affine=True, relu_slope=0.0):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not bn_affine)
        self.bn = nn.BatchNorm2d(out_channels) if bn_affine else nn.Identity()
        self.relu = nn.LeakyReLU(relu_slope, inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))