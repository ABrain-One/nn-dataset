import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

def conv_bn_no_relu(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup)
    )

def conv_bn1X1(inp, oup, stride, leaky=0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, stride, padding=0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

class SEModule(nn.Module):

    def __init__(self, channels, reduction):
        super(SEModule, self).__init__()
        reduction_dim = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1   = nn.Conv2d(channels, reduction_dim, kernel_size=1, padding=0, bias=True)
        self.relu  = nn.ReLU(inplace=True)
        self.fc2   = nn.Conv2d(reduction_dim, channels, kernel_size=1, padding=0, bias=True)

    def forward(self, x):
        b, c, _, _ = x.shape
        x_pool = self.avg_pool(x)
        x_fc1  = self.fc1(x_pool)
        x_fc1  = self.relu(x_fc1)
        x_fc2  = self.fc2(x_fc1)
        return x * x_fc2.sigmoid()

class Block(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1, leaky=0, affine=True):
        super().__init__()
        self.se = SEModule(in_channels, 4)
        self.conv = conv_bn(in_channels, in_channels, stride)
        self.conv_dw = conv_bn_no_relu(in_channels, out_channels, stride)

    def forward(self, x):
        x = self.se(x)
        x = self.conv(x)
        x = self.conv_dw(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.features = self.build_features(in_channels, 32, prm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, num_classes)

        self.apply(self.weight_init)
        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = self.build_optimizer(prm, self.parameters())

    def build_features(self, in_channels, width, prm):
        layers = []
        layers += [
            Block(in_channels, width, stride=2, expand_ratio=1, leaky=0.1),
            Block(width, width, stride=1, expand_ratio=3, leaky=0.1),
            Block(width, width, stride=1, expand_ratio=3, leaky=0.1),
            nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        ]
        return nn.Sequential(*layers)

    def build_optimizer(self, prm, parameters):
        lr = prm.get('lr', 0.01)
        return torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=0.9,
            weight_decay=0.00004
        )

    def weight_init(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}