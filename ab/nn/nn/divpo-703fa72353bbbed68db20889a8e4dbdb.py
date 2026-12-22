import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv2 = ConvBNReLU(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = ConvBNReLU(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        residual = self.conv1(x)
        out = self.conv2(residual)
        out += self.skip(x)
        return torch.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = nn.Sequential(
            ConvBNReLU(in_channels=in_shape[1], out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ResBlock(in_channels=64, out_channels=128, stride=1),
            ConvBNReLU(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ResBlock(in_channels=128, out_channels=256, stride=1),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        self.in_channels = in_shape[1]
        self.in_size = in_shape[2:]
        self._build(in_shape, out_shape, prm)
        self.total_params = self.get_parameter_count()

    def _build(self, in_shape, out_shape, prm):
        self.feature = ResBlock(in_channels=self.in_channels, out_channels=256, stride=1)
        self.core = ConvBNReLU(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.flat = nn.Flatten()
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

    def get_parameter_count(self):
        return sum(p.nelement() for p in self.parameters())

    def forward(self, x):
        # x shape: [N, C, H, W]
        # -> [N, 64, H, W]
        x = self.features(x)
        # -> [N, 256, 6, 6]
        x = self.avgpool(x)
        # -> [N, 256, 6, 6]
        x = self.flat(x)
        # -> [N, 256*6*6]
        x = self.dropout(x)
        # -> [N, num_classes]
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

def supported_hyperparameters():
    return {'lr', 'momentum'}