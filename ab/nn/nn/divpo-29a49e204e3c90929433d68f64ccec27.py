import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )

        # EfficientNet inspired backbone
        # Uses inverted residual blocks (depthwise conv for bottleneck)
        # Block params: 32->16/16-32 8->8-24 8->16-48 8->24-80 8->32-112 (no-change, 32->16, 24->24, 48->48, 80->80, 112->112)
        # Last block in_ch-out_ch-expand_ratio-out_ch-num_blocks
        # (32-40-1-40-2, 40-80-2-80-2, 80-160-4-160-2, 160-320-4-320-2, 320-320-4-320-4)
        # 500000 <= 320*4 + 48*4*2 + 112*4*2 + 112*4*2 + 80*4*2 + 32*3*2*20 (544, 640, 640, 1344, 640, 320)
        self.b0 = InvertedResidual(32, 40, 2, 1)  # 32*2 -> 40
        self.b1 = InvertedResidual(40, 40, 1, 6)  # 40*1 -> 40*6 -> 40
        self.b2 = InvertedResidual(40, 80, 2, 6)  # 40 -> 80*2 -> 80*6 -> 80
        self.b3 = InvertedResidual(80, 160, 2, 6)  # 80 -> 160*2 -> 160*6 -> 160
        self.b4 = InvertedResidual(160, 320, 2, 6)  # 160 -> 320*2 -> 320*6 -> 320

        mid_channels = 320
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(mid_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self._forward_impl(x)
        return x

    def _forward_impl(self, x):
        x = self.b0(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()