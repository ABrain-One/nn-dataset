import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 64, kernel_size=3, stride=1, padding=1)
        self.res1 = ResBlock(64)
        self.res2 = ResBlock(64)
        self.res3 = ResBlock(64)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self._create_layer(in_channels=self.in_channels, num_classes=out_shape[0], prm=prm)
        self.in_channels = 64
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            self.conv1,
            self.res1,
            self.res2,
            self.res3,
            self.avgpool
        )
        self.summary_size = 64 * 6 * 6
        self._build(in_shape, out_shape, prm)
        self.train_setup(prm)

    def _create_layer(self, in_channels, num_classes, prm):
        self.layer4 = ResBlock(in_channels)
        self.layer5 = nn.Conv2d(in_channels, 128, kernel_size=1, stride=1)
        self.layer6 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        self.features = nn.Sequential(
            self.layer4,
            self.layer5,
            self.layer6,
            self.dropout,
            self.avgpool
        )
        self.total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build(self, in_shape, out_shape, prm):
        self.features = nn.Sequential(
            self.conv1,
            self.res1,
            self.res2,
            self.res3,
            self.avgpool
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.classifier = nn.Linear(64, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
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

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}