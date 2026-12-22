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
            self._make_layer(ConvBlock, 32, 64, kernel_size=3, padding=1, bn_affine=True, relu_inplace=True, sec_block_size=1, max_pool=False, se_reduction_ratio=None),  # 32x32 -> 16x16
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 64, 128, kernel_size=3, padding=1, bn_affine=True, relu_inplace=True, sec_block_size=1, max_pool=False, se_reduction_ratio=None),  # 16x16 -> 8x8
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_layer(ConvBlock, 128, 256, kernel_size=3, padding=1, bn_affine=True, relu_inplace=True, sec_block_size=1, max_pool=False, se_reduction_ratio=None),  # 8x8 -> 4x4
        )
        
        self.classifier = nn.Linear(256, num_classes)

    def _make_layer(self, block, in_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace, sec_block_size, max_pool, se_reduction_ratio):
        layers = []
        layers.append(block(in_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace, se_reduction_ratio))
        for _ in range(1, sec_block_size):
            layers.append(block(out_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace, se_reduction_ratio))
        if max_pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2, padding=0))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = x.mean(3).mean(2)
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
    def __init__(self, in_channels, out_channels, kernel_size, padding, bn_affine, relu_inplace, se_reduction_ratio):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, affine=bn_affine)
        self.relu = nn.ReLU(inplace=relu_inplace)
        # SE Module
        self.se = SELayer(channel=out_channels, reduction=se_reduction_ratio) if se_reduction_ratio is not None else nn.Identity()
        self.out_channels = out_channels

    def forward(self, x):
        identity = x
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.se(out)
        return out if identity.size(1) != self.out_channels else out + identity[:, identity.size(1)//2:, :, :]

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)