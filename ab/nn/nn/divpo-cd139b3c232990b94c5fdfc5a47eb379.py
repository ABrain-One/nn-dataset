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
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.last_channels = 32
        self.features = self.make_layers([
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 2, 2),
            InvertedResidual(32, 64, 2, 2),
            InvertedResidual(64, 64, 1, 1),
            InvertedResidual(64, 64, 2, 2),
            InvertedResidual(64, 96, 2, 2),
            InvertedResidual(96, 96, 1, 1),
            InvertedResidual(96, 96, 1, 1),
            InvertedResidual(96, 96, 1, 1),
            InvertedResidual(96, 128, 2, 2),
            InvertedResidual(128, 128, 1, 1),
            InvertedResidual(128, 128, 1, 1),
            InvertedResidual(128, 128, 1, 1),
            InvertedResidual(128, 160, 2, 2),
            InvertedResidual(160, 160, 1, 1),
            InvertedResidual(160, 160, 1, 1),
            InvertedResidual(160, 160, 1, 1),
            InvertedResidual(160, 192, 2, 2),
            InvertedResidual(192, 192, 1, 1),
            InvertedResidual(192, 192, 1, 1),
            InvertedResidual(192, 192, 1, 1),
            InvertedResidual(192, 224, 2, 2),
            InvertedResidual(224, 224, 1, 1),
            InvertedResidual(224, 224, 1, 1),
            InvertedResidual(224, 224, 1, 1),
            InvertedResidual(224, 256, 2, 2),
            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),
        ])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.device = device

    def make_layers(self, cfg):
        layers = []
        for v in cfg:
            if v is None:
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [v]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        opt_lr = prm.get('lr', 0.001)
        opt_m = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=opt_lr,
            momentum=opt_m,
            weight_decay=1e-4,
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()