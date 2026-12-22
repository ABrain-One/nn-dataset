import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_shape[1], 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage1 = nn.Sequential(
            Block(64, 64, stride=1, expand_ratio=1, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device),
            Block(64, 64, stride=1, expand_ratio=1, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device)
        )
        self.stage2 = nn.Sequential(
            Block(64, 128, stride=2, expand_ratio=4, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device),
            Block(128, 128, stride=1, expand_ratio=4, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device)
        )
        self.stage3 = nn.Sequential(
            Block(128, 256, stride=2, expand_ratio=3, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device),
            Block(256, 256, stride=1, expand_ratio=3, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device),
            Block(256, 256, stride=1, expand_ratio=3, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device)
        )
        self.stage4 = nn.Sequential(
            Block(256, 512, stride=2, expand_ratio=6, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device),
            Block(512, 512, stride=1, expand_ratio=6, bn_eps=1e-5, bn_momentum=0.9, se_ratio=None, drop_connect_rate=None, device=device)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.max_pool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, bn_eps, bn_momentum, se_ratio, drop_connect_rate, device):
        super(Block, self).__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim, eps=bn_eps, momentum=bn_momentum))
            layers.append(nn.ReLU6(inplace=True))
        layers += [
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim, eps=bn_eps, momentum=bn_momentum),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum),
        ]
        self.layers = nn.Sequential(*layers)
        if drop_connect_rate is not None and drop_connect_rate > 0:
            self.drop_connect = nn.Dropout(p=drop_connect_rate)
        else:
            self.drop_connect = nn.Identity()

    def forward(self, x):
        identity = x
        x = self.layers(x)
        if self.use_res_connect:
            x = self.drop_connect(x) + identity
        return x