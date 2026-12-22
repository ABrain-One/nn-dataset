import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expansion
        hidden_channels = int(in_channels * expansion)
        self.use_res = stride != 1 or in_channels != out_channels

        if self.use_res and in_channels == out_channels and stride == 1:
            self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False)
        else:
            self.depthwise = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.use_res:
            return x + self.depthwise(x)
        else:
            return self.depthwise(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            Block(32, 32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            Block(64, 64),
            Block(64, 64),
            nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.classifier = nn.Linear(32, num_classes)

        self.dropout_rate = prm.get('dropout', 0.0)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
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

                                     
###############################################
# Best Practices:
#  - Use 3-layer blocks (e.g., [self.conv1, self.bn1, self.relu, self.conv2, self.bn2])
#  - Add 3x3 or 1x1 convs after each block (e.g., [self.depthwise, self.conv_project])
#  - Implement 2-layer blocks (e.g., [self.depthwise, self.bottleneck_conv])
#  - Use blocks (self.depthwise, self.bottleneck_conv) instead of layers (self.depthwise_conv, self.bottleneck_conv)
#  - Add 3x3 or 1x1 convs to self.bottleneck_conv (e.g., self.conv_project << nn.Sequential(depthwise_conv_block, self.conv_project))
#  - Use 2-3 layers after each 3x3 block (e.g., [self.depthwise, self.conv1, self.bn1, self.relu, self.conv2, self.bn2, self.depthwise])
#  - Use depthwise convolutions (self.depthwise) instead of 3x3 convolutions.
###############################################