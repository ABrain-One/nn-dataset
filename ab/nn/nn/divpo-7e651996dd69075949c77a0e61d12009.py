import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.channel_expand_ratio = expand_ratio
        self.in_channels = in_channels
        self.out_channels = out_channels

        hidden_channel = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and self.in_channels == out_channels

        self.block = nn.Sequential(
            # Pointwise convolution
            nn.Conv2d(in_channels=in_channels, out_channels=hidden_channel, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # Depthwise convolution
            nn.Conv2d(in_channels=hidden_channel, out_channels=hidden_channel, kernel_size=3, stride=stride, padding=1, groups=hidden_channel, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # Pointwise convolution
            nn.Conv2d(in_channels=hidden_channel, out_channels=out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.0)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(in_channels=32, out_channels=32, stride=1, expand_ratio=1),
            nn.Dropout(p=self.dropout),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=self.dropout)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, self.num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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