import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def make_divisible(v, divisor=8, min_value=None):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < v:
        new_v += divisor
    return new_v

class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class EfficientNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, dropout_rate, drop_connect_rate):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.dropout_rate = dropout_rate
        self.drop_connect_rate = drop_connect_rate

        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            ConvBNReLU(in_channels, in_channels * expand_ratio, kernel_size=1, padding=0),
            ConvBNReLU(in_channels * expand_ratio, out_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2),
        )

        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()

    def forward(self, x):
        if self.use_res_connect:
            return x + self.dropout(self.conv(x))
        else:
            return self.dropout(self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = prm.get('dropout', 0.0)
        self.drop_connect_rate = 0.2
        self.expand_ratio = 4
        self.kernel_size = 3
        self.stride = 2
        self.out_channels = 16
        self.num_blocks = 2
        self.block = EfficientNetBlock

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.out_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers.append(ConvBNReLU(self.in_channels, self.out_channels, kernel_size=3, padding=1))

        for i in range(self.num_blocks):
            out_channels = self.out_channels * (i % 2 + 2)
            layers.append(self.block(self.out_channels, out_channels, kernel_size=self.kernel_size, stride=self.stride, expand_ratio=self.expand_ratio, dropout_rate=self.dropout_rate, drop_connect_rate=self.drop_connect_rate))
            self.out_channels = out_channels
            self.stride = 1

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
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