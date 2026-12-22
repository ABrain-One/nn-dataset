import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = round(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.last_channels = 32
        self.features = self._make_layers([
            # IR block (expand_ratio=2, repeat 2 times)
            [32, 32, 2, 2],
            [32, 32, 1, 1],
            # Conv2d (in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
            [32, 32, 1, 2],
            [32, 32, 1, 1],
            # IR block (expand_ratio=4, repeat 2 times)
            [32, 32, 4, 2],
            [32, 32, 1, 1],
            # Conv2d (in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
            [32, 32, 1, 2],
            [32, 32, 1, 1],
            # IR block (expand_ratio=8, repeat 2 times)
            [32, 32, 8, 2],
            [32, 32, 1, 1],
            # Conv2d (in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
            [32, 32, 1, 2],
            [32, 32, 1, 1],
            # IR block (expand_ratio=8, repeat 2 times)
            [32, 32, 8, 2],
            [32, 32, 1, 1],
            # Conv2d (in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
            [32, 32, 1, 2],
            [32, 32, 1, 1],
            # IR block (expand_ratio=4, repeat 2 times)
            [32, 32, 4, 2],
            [32, 32, 1, 1],
            # Conv2d (in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
            [32, 32, 1, 2],
            [32, 32, 1, 1],
            # IR block (expand_ratio=2, repeat 2 times)
            [32, 32, 2, 2],
            [32, 32, 1, 1]
        ])

        self._init_weight()
        self.last_pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, num_classes)

    def _make_layers(self, cfg):
        layers = []
        for v in cfg:
            if v[0] != 'IR':
                layers += [InvertedResidual(self.last_channels, v[1], v[2], v[3])]
                self.last_channels = v[1]
            else:
                layers += [InvertedResidual(self.last_channels, v[1], v[2], v[3])]
                self.last_channels = v[1]
        return nn.Sequential(*layers)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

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

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.features(x)
        x = self.last_pooling(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x