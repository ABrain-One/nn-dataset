import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class ChannelShuffle(nn.Module):
    def __init__(self, group):
        super(ChannelShuffle, self).__init__()
        self.group = group

    def forward(self, x):
        batchsize, num_channels, height, width = x.size()
        channels_per_group = num_channels // self.group
        x = x.view(batchsize, self.group, channels_per_group, height, width)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(batchsize, num_channels, height, width)
        return x


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.channel_shuffle = ChannelShuffle(2)
        self.layer2 = self._make_layer(32, 64, 4, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])

        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.momentum = prm.get('momentum', 0.9)
        self.lr = float(prm.get('lr', 0.01))

        self.features = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            self.layer1,
            self.channel_shuffle,
            self.layer2,
            self.avgpool
        )

        self.in_channels = 64
        self.num_classes = out_shape[0]

    def _make_layer(self, in_planes, planes, blocks, stride):
        layers = [nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(planes))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(blocks):
            layers.append(nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(planes))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def initialize(self, prm, data):
        self.prm = nn.ParameterDict(
            lr=nn.Parameter(torch.tensor(prm['lr'])),
            momentum=nn.Parameter(torch.tensor(prm['momentum']))
        )
        self.to(self.device)
        self.train_setup(prm)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
        )
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}