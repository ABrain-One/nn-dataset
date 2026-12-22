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
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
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
        self.in_channels = in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.groups = 1
        self.width_per_group = 64 // self.groups
        self.mid_channels = self.width_per_group * 4
        self.conv1 = nn.Conv2d(in_channels, self.width_per_group, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.width_per_group)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = nn.Sequential(
            BottleneckBlock(self.width_per_group, self.mid_channels, self.width_per_group * 4, stride=1, downsample=nn.Sequential(
                nn.Conv2d(self.width_per_group, self.width_per_group * 4, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(self.width_per_group * 4),
            )),
            *[BottleneckBlock(self.width_per_group * 4, self.mid_channels, self.width_per_group * 4) for _ in range(2)]
        )
        self.layer2 = nn.Sequential(
            BottleneckBlock(self.width_per_group * 4, self.mid_channels * 2, self.width_per_group * 8, stride=2, downsample=nn.Sequential(
                nn.Conv2d(self.width_per_group * 4, self.width_per_group * 8, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(self.width_per_group * 8),
            )),
            *[BottleneckBlock(self.width_per_group * 8, self.mid_channels * 2, self.width_per_group * 8) for _ in range(2)]
        )
        self.layer3 = nn.Sequential(
            BottleneckBlock(self.width_per_group * 8, self.mid_channels * 4, self.width_per_group * 16, stride=2, downsample=nn.Sequential(
                nn.Conv2d(self.width_per_group * 8, self.width_per_group * 16, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(self.width_per_group * 16),
            )),
            *[BottleneckBlock(self.width_per_group * 16, self.mid_channels * 4, self.width_per_group * 16) for _ in range(2)]
        )
        self.layer4 = nn.Sequential(
            BottleneckBlock(self.width_per_group * 16, self.mid_channels * 8, self.width_per_group * 32, stride=2, downsample=nn.Sequential(
                nn.Conv2d(self.width_per_group * 16, self.width_per_group * 32, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(self.width_per_group * 32),
            )),
            *[BottleneckBlock(self.width_per_group * 32, self.mid_channels * 8, self.width_per_group * 32) for _ in range(2)]
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.width_per_group * 32, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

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