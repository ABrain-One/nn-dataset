import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV3Block(nn.Module):
    def __init__(self, in_channels, out_channels, expand_ratio, kernel_size, stride):
        super(MobileNetV3Block, self).__init__()
        self.block = InvertedResidual(in_channels, out_channels, stride, expand_ratio)
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        dropout = prm.get('dropout', 0.2)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            MobileNetV3Block(16, 16, expand_ratio=1, kernel_size=3, stride=1),
            MobileNetV3Block(16, 24, expand_ratio=6, kernel_size=3, stride=2),
            MobileNetV3Block(24, 24, expand_ratio=6, kernel_size=5, stride=1),
            MobileNetV3Block(24, 40, expand_ratio=6, kernel_size=5, stride=2),
            MobileNetV3Block(40, 40, expand_ratio=6, kernel_size=5, stride=1),
            MobileNetV3Block(40, 80, expand_ratio=6, kernel_size=3, stride=2),
            nn.Sequential(*[MobileNetV3Block(80, 80, expand_ratio=6, kernel_size=3, stride=1) for _ in range(9)]),
            MobileNetV3Block(80, 96, expand_ratio=6, kernel_size=5, stride=1),
            MobileNetV3Block(96, 96, expand_ratio=6, kernel_size=5, stride=2),
            nn.Sequential(*[MobileNetV3Block(96, 96, expand_ratio=6, kernel_size=5, stride=1) for _ in range(6)]),
            MobileNetV3Block(96, 320, expand_ratio=6, kernel_size=3, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(320, num_classes)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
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