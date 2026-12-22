import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.use_expand_conv = expand_ratio != 1

        # Pointwise convolution
        self.conv_expand = nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False)
        self.bn_expand = nn.BatchNorm2d(hidden_dim)

        # Depthwise convolution
        self.depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False)
        self.bn_depthwise = nn.BatchNorm2d(hidden_dim)

        # Pointwise convolution
        self.conv_project = nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False)
        self.bn_project = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.use_expand_conv:
            x = self.relu(self.bn_expand(self.conv_expand(x)))

        x = self.relu(self.bn_depthwise(self.depthwise_conv(x)))

        if self.use_res_connect:
            x = x + x

        x = self.bn_project(self.conv_project(x))
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.block1 = self._make_block(32, 16, 2, 1, 2)
        self.block2 = self._make_block(16, 24, 2, 6, 2)
        self.block3 = self._make_block(24, 32, 2, 6, 3)
        self.block4 = self._make_block(32, 64, 2, 4, 4)
        self.block5 = self._make_block(64, 96, 2, 4, 3)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(96, num_classes)
        )

        self._initialize_weights()

    def _make_block(self, in_channels, out_channels, blocks_per_group, expand_ratio, num_groups):
        block_list = []
        for i in range(blocks_per_group):
            if i == 0:
                block_list.append(InvertedResidual(in_channels, out_channels, 2 if i == 0 else 1, expand_ratio))
            else:
                block_list.append(InvertedResidual(out_channels, out_channels, 1, expand_ratio))

        return nn.Sequential(*block_list)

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

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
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