import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(in_channels, out_channels, kernel_size, stride = 1, padding = 1, groups = 1, bias = False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups = groups, bias = bias),
        nn.BatchNorm2d(out_channels)
    )

def conv_bn1x1(in_channels, out_channels, stride, bias = False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, stride, padding = 0, bias = bias),
        nn.BatchNorm2d(out_channels)
    )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.layer0 = conv_bn(in_channels, 32, 3, 2, 1)
        self.layer1 = conv_bn(32, 32, 3, 1, 1)
        self.layer2 = conv_bn(32, 64, 3, 2, 1)
        self.layer3 = conv_bn(64, 64, 3, 1, 1)
        self.layer4 = conv_bn(64, 128, 3, 2, 1)
        self.layer5 = conv_bn(128, 128, 3, 1, 1)
        self.layer6 = conv_bn(128, 256, 3, 2, 1)
        self.layer7 = conv_bn(256, 256, 3, 1, 1)
        self.layer8 = conv_bn(256, 512, 3, 2, 1)
        self.layer9 = conv_bn(512, 512, 3, 1, 1)
        self.layer10 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.layer8(x)
        x = self.layer9(x)
        x = self.layer10(x)
        x = self.dropout(x)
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