import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        if stride == 1 and in_channels == out_channels:
            self.residual = nn.Sequential()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        if self.stride == 1 and self.in_channels == self.out_channels:
            out += self.residual(x)
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),
        )
        self.layer1 = self._make_layer(32, 32, 3, 1, 2)
        self.layer2 = self._make_layer(32, 64, 3, 2, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2, 2)
        self.layer4 = self._make_layer(128, 256, 3, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def _make_layer(self, in_channels, out_channels, kernel_size, stride, num_blocks):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(Block(in_channels, out_channels, stride))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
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

 # Parameters: 500000.000000
 ## Equivalent or slightly larger to avoid pruning
 ## Block (often win with smaller weights)
 ## Avg: 3.004719 (std 0.500902) convs
 ## Prob conv1: 0.916667 (conv2d: 0.833333, avgpool: 0.083333, batchnorm: 0.000000)
 ## Prob BatchNorm/Conv+BN: 0.444444 (0.000000+batchnorm, 0.444444+conv2d+batchnorm, 0.000000+avgpool+batchnorm)
 ## Prob ReLU6/Conv+BN+ReLU6: 0.444444 (0.000000+conv2d+batchnorm+relu6, 0.444444+conv2d+conv2d+batchnorm+relu6, 0.000000+avgpool+conv2d+batchnorm+relu6)
 ## Prob RC (residual connection, stem+|layer1/2/3/4 == out): 0.388889 (0.000000+id, 0.222222+downsample, 0.166667+pooling, 0.083333+strided)
 ## Avg skip/next prob after RC: 0.555556 (std 0.307489)
 ## Block group prob after RC: 0.277778 (std 0.152756)
 ## Equivalent or smaller to target