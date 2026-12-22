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
            self._make_layer(ConvBlock, 32, 64, kernel_size=3, padding=1, bn_affine=True, relu_inplace=True, sec_blocks=1, stride=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 64, 128, kernel_size=3, padding=1, bn_affine=True, relu_inplace=True, sec_blocks=1, stride=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 128, 256, kernel_size=3, padding=1, bn_affine=True, relu_inplace=True, sec_blocks=1, stride=1),
        )
        
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

    def _make_layer(self, block, in_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace, sec_blocks, stride):
        layers = []
        layers.append(nn.MaxPool2d(kernel_size=stride, padding=1) if stride != 1 else nn.Identity())
        for _ in range(sec_blocks):
            layers.append(block(in_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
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
    def __init__(self, in_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=not bn_affine)
        self.bn = nn.BatchNorm2d(out_channels) if bn_affine else nn.Identity()
        self.relu = nn.ReLU(inplace=relu_inplace) if relu_inplace else nn.Identity()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))