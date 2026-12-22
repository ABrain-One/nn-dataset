import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise separable convolution block w/ optional SE-path """

    def __init__(self, in_channels, dw_kernel_size=3, se_ratio=0.25, stride=1, expand_ratio=1, act_layer=nn.ReLU):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels * expand_ratio
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv1_bn = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=dw_kernel_size, stride=stride, padding=dw_kernel_size // 2, groups=out_channels, bias=False)
        self.conv2_bn = nn.BatchNorm2d(out_channels)
        self.act = act_layer(inplace=True)
        self.conv3 = nn.Conv2d(out_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv3_bn = nn.BatchNorm2d(in_channels)

        # Squeeze and excitation path
        if se_ratio > 0:
            squeeze_channels = max(1, int(in_channels * se_ratio))
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Conv2d(in_channels, squeeze_channels, kernel_size=1, padding=0),
                nn.ReLU(inplace=True),
                nn.Conv2d(squeeze_channels, in_channels, kernel_size=1, padding=0),
                nn.Sigmoid()
            )
        else:
            self.se = nn.Identity()

    def forward(self, x):
        x = self.conv1_bn(self.conv1(x))
        x = self.conv2_bn(self.conv2(x))
        x = self.act(x)
        x = self.conv3_bn(self.conv3(x))
        x = self.se(x) * x
        return x


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.body = nn.Sequential(
            Block(16, se_ratio=0.25),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
            Block(16, dw_kernel_size=3, stride=1, se_ratio=0.25),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
            Block(16, dw_kernel_size=3, stride=1, se_ratio=0.25),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(16 * 6 * 6, num_classes)

        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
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

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_verbose(self):
        return {'lr', 'momentum'}
    def supported_hyperparameters_with_weight_decay(self):
        return {'lr', 'momentum', 'weight_decay'}
    def supported_hyperparameters_with_dropout(self):
        return {'lr', 'momentum', 'dropout'}