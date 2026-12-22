import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_channels, 16)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)

        if self.skip:
            out = out + x
        out = self.relu(out)
        return out

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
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
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2)
        )
        self.layer1 = self._make_layer(Block, 128, 256, 3, stride=2)
        self.layer2 = self._make_layer(Block, 256, 512, 3, stride=2)
        self.layer3 = self._make_layer(Block, 512, 1024, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def _make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

# Edge-friendly latency tuning parameters (if needed):
# OPTIMIZED_BLOCK_CONFIG = {
#     'Block': {
#         'expansion': 1.5,
#         'se_reduction': 8,
#         'skip_connect': 0.3
#     }
# }

# def create_block_with_config(in_channels, out_channels, stride=1):
#     expansion = OPTIMIZED_BLOCK_CONFIG['Block'].get('expansion', 6)
#     se_reduction = OPTIMIZED_BLOCK_CONFIG['Block'].get('se_reduction', 16)
#     skip_connect = OPTIMIZED_BLOCK_CONFIG['Block'].get('skip_connect', 0.2)

#     return Block(
#         in_channels,
#         out_channels,
#         stride=stride,
#         expansion=expansion,
#         se_reduction=se_reduction,
#         skip_connect_prob=skip_connect
#     )

# class Net(nn.Module):
#     def __init__(self, in_shape, out_shape, prm, device):
#         super().__init__()
#         self.device = device
#         in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
#         num_classes = out_shape[0]
#         self.stem = nn.Sequential(
#             nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2),
#             create_block_with_config(32, 32),
#             create_block_with_config(32, 64, stride=2),
#             create_block_with_config(64, 128, stride=2)
#         )
#         self.layer1 = self._make_layer(
#             create_block_with_config,
#             128, 256, 3, stride=2,
#             expansion=OPTIMIZED_BLOCK_CONFIG['Block'].get('expansion', 6),
#             se_reduction=OPTIMIZED_BLOCK_CONFIG['Block'].get('se_reduction', 16),
#             skip_connect_prob=OPTIMIZED_BLOCK_CONFIG['Block'].get('skip_connect', 0.2)
#         )
#         self.layer2 = self._make_layer(
#             create_block_with_config,
#             256, 512, 3, stride=2,
#             expansion=OPTIMIZED_BLOCK_CONFIG['Block'].get