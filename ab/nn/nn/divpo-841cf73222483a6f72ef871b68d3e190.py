import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = Block(in_shape[1], 64, kernel_size=3, padding=1)
        self.layer1 = self.make_layer(Block, 64, 2, stride=1)
        self.layer2 = self.make_layer(Block, 128, 2, stride=2)
        self.layer3 = self.make_layer(Block, 256, 2, stride=2)
        self.layer4 = self.make_layer(Block, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 512 * 6 * 6
        num_classes = out_shape[0]
        self.classifier = nn.Linear(in_channels, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, block, channels, blocks, stride=1):
        layers = []
        layers.append(block(self.stem.conv.out_channels, channels, stride=stride))
        self.stem.conv.out_channels = channels
        for _ in range(1, blocks):
            layers.append(block(channels, channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __next_block_size(self, i):
        base_sizes = [32, 32, 64, 128, 256, 512]
        return base_sizes[i % len(base_sizes)]

    def __next_channels(self, i):
        base_channels = [64, 128, 256, 512, 512, 512]
        return base_channels[i % len(base_channels)]

    def __next_groups(self, i):
        base_groups = [1, 2, 4, 8, 16, 32]
        return base_groups[i % len(base_groups)]

    def __next_dilation(self, i):
        base_dilation = [1, 2, 4, 8, 16, 32]
        return base_dilation[i % len(base_dilation)]

    def __next_padding(self, i):
        base_padding = [1, 2, 4, 8, 16, 32]
        return base_padding[i % len(base_padding)]

    def __next_stride(self, i):
        base_stride = [1, 2, 2, 2, 2, 2]
        return base_stride[i % len(base_stride)]

    def __next_kernel_size(self, i):
        base_kernel_size = [3, 3, 3, 3, 3, 3]
        return base_kernel_size[i % len(base_kernel_size)]