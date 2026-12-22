import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        assert in_channels == 3, 'Expected channels-first (C, H, W) input with C=3 (RGB), got input with C=%d.' % in_channels

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.layer2 = nn.Sequential(
            InvertedResidual(32, 32, stride=1, expand_ratio=3),
            InvertedResidual(32, 32, stride=1, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        inverted_residual_kernel_size = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        inverted_residual_out_channels = [32, 32, 32, 32, 32, 32, 32, 32, 32, 32]
        inverted_residual_stride = [1, 1, 1, 1, 2, 1, 2, 1, 1, 1]
        inverted_residual_expand_ratio = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        inverted_residual_layers = []
        for kernel_size, out_channels, stride, expand_ratio in zip(
                inverted_residual_kernel_size, inverted_residual_out_channels, inverted_residual_stride, inverted_residual_expand_ratio):
            inverted_residual_layers.append(
                InvertedResidual(in_channels=in_channels, out_channels=out_channels, stride=stride, expand_ratio=expand_ratio)
            )
            in_channels = out_channels
            inverted_residual_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        inverted_residual_layers = nn.Sequential(*inverted_residual_layers)
        inverted_residual_channels = [32, 32, 32, 32, 32, 32, 32, 32, 32, 32]
        inverted_residual_channels_sum = [32, 64, 96, 128, 160, 192, 224, 256, 288, 320]
        inverted_residual_layers = inverted_residual_layers[:inverted_residual_channels_sum.index(in_channels)]

        self.layer3 = nn.Sequential(*inverted_residual_layers)
        self.layer4 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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