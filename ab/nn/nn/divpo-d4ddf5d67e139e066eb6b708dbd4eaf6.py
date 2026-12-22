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
        
        self.relu_post = nn.ReLU(inplace=True)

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
        out = self.relu_post(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.depth = 56  # ResNet-32 uses depth 56 (2 * [9] + 2)
        self.block_sizes = [16, 32, 64]
        self.strides = [1, 2, 2]

        self.stem = nn.Conv2d(self.in_channels, self.block_sizes[0], kernel_size=7, stride=self.strides[0], padding=3)
        self.bn = nn.BatchNorm2d(self.block_sizes[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        self.layer1 = nn.Sequential(
            BottleneckBlock(self.block_sizes[0], 16, self.block_sizes[1], stride=self.strides[1], downsample=nn.Sequential(
                nn.Conv2d(self.block_sizes[0], self.block_sizes[1], kernel_size=1, stride=self.strides[1]),
                nn.BatchNorm2d(self.block_sizes[1])
            )),
            *[BottleneckBlock(self.block_sizes[1], 16, self.block_sizes[1]) for _ in range(8)]
        )

        self.layer2 = nn.Sequential(
            BottleneckBlock(self.block_sizes[1], 32, self.block_sizes[2], stride=self.strides[2], downsample=nn.Sequential(
                nn.Conv2d(self.block_sizes[1], self.block_sizes[2], kernel_size=1, stride=self.strides[2]),
                nn.BatchNorm2d(self.block_sizes[2])
            )),
            *[BottleneckBlock(self.block_sizes[2], 32, self.block_sizes[2]) for _ in range(8)]
        )

        self.layer3 = nn.Sequential(
            BottleneckBlock(self.block_sizes[2], 64, self.block_sizes[2]),  # no downsample
            *[BottleneckBlock(self.block_sizes[2], 64, self.block_sizes[2]) for _ in range(8)]
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.block_sizes[2], self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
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
            momentum=prm.get('momentum', 0.9)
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