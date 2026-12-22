import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(in_channels, out_channels, stride = 1, groups = 1, dilation = 1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3,
            stride,
            1,
            dilation,
            groups,
            bias = False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace = True)
    )

def depthwise_conv_bn(in_channels, out_channels, stride = 1, dilation = 1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            in_channels,
            3,
            stride,
            1,
            dilation,
            in_channels,
            bias = False
        ),
        nn.BatchNorm2d(in_channels),
        nn.ReLU6(inplace = True)
    )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.features = nn.Sequential(
            conv_bn(in_channels, 32, stride=2),
            depthwise_conv_bn(32, 32, stride=1, dilation=2),
            conv_bn(32, 64, stride=2),
            depthwise_conv_bn(64, 64, stride=1, dilation=2),
            conv_bn(64, 128, stride=2),
            depthwise_conv_bn(128, 128, stride=1, dilation=2),
            nn.AdaptiveAvgPool2d(6),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 1024),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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