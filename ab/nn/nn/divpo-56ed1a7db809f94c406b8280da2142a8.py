import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.block_layers = [7, 8, 9]  # Layers for each block group
        self.block_channels = [64, 128, 256, 512]  # Output channels for each block group

        self.conv1 = nn.Conv2d(self.in_channels, self.block_channels[0], kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(self.block_channels[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = nn.Sequential(*[
            BottleneckBlock(self.block_channels[0], self.block_channels[0] // 4, self.block_channels[1], stride=1,
                            downsample=nn.Sequential(nn.Conv2d(self.block_channels[0],
                                                               self.block_channels[1],
                                                               kernel_size=1, stride=1, bias=False),
                                                    nn.BatchNorm2d(self.block_channels[1])))
        ] + [
            BottleneckBlock(self.block_channels[1], self.block_channels[1] // 4, self.block_channels[1]) for _ in range(self.block_layers[0] - 1)
        ])

        self.layer2 = nn.Sequential(*[
            BottleneckBlock(self.block_channels[1], self.block_channels[1] // 4, self.block_channels[2], stride=2,
                            downsample=nn.Sequential(nn.Conv2d(self.block_channels[1],
                                                               self.block_channels[2],
                                                               kernel_size=1, stride=2, bias=False),
                                                    nn.BatchNorm2d(self.block_channels[2])))
        ] + [
            BottleneckBlock(self.block_channels[2], self.block_channels[2] // 4, self.block_channels[2]) for _ in range(self.block_layers[1] - 1)
        ])

        self.layer3 = nn.Sequential(*[
            BottleneckBlock(self.block_channels[2], self.block_channels[2] // 4, self.block_channels[3], stride=2,
                            downsample=nn.Sequential(nn.Conv2d(self.block_channels[2],
                                                               self.block_channels[3],
                                                               kernel_size=1, stride=2, bias=False),
                                                    nn.BatchNorm2d(self.block_channels[3])))
        ] + [
            BottleneckBlock(self.block_channels[3], self.block_channels[3] // 4, self.block_channels[3]) for _ in range(self.block_layers[2] - 1)
        ])

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.block_channels[3], self.num_classes)

        self._initialize_weights()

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
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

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