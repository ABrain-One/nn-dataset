import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, inp * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(inp * expand_ratio, inp * expand_ratio, 3, stride, 1, groups=inp * expand_ratio, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(inp * expand_ratio, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.num_classes = out_shape[0]
        self.channels = [32, 64, 128, 256, 512]
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], self.channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(self.channels[0], self.channels[0], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[0], self.channels[0], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[0], self.channels[1], stride=2, expand_ratio=2),
            InvertedResidual(self.channels[1], self.channels[1], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[1], self.channels[1], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[1], self.channels[2], stride=2, expand_ratio=2),
            InvertedResidual(self.channels[2], self.channels[2], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[2], self.channels[2], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[2], self.channels[3], stride=2, expand_ratio=2),
            InvertedResidual(self.channels[3], self.channels[3], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[3], self.channels[3], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[3], self.channels[4], stride=2, expand_ratio=2),
            InvertedResidual(self.channels[4], self.channels[4], stride=1, expand_ratio=1),
            InvertedResidual(self.channels[4], self.channels[4], stride=1, expand_ratio=1),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.channels[4], self.num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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