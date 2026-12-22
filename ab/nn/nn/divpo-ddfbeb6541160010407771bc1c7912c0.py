import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.incipient_layer = InceptionLayer(64)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Linear(7 * 7 * 64, self.num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.Linear)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.incipient_layer(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

class InceptionLayer(nn.Module):
    def __init__(self, in_channels):
        super(InceptionLayer, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True))

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, 96, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(True),
            nn.Conv2d(96, 128, kernel_size=3, padding=1, bias=False, dilation=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True))

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False, dilation=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True))

        self.channel_cat = nn.Sequential(
            nn.Conv2d(224, 64, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True))

    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        concat_feature = torch.cat([branch1, branch2, branch3], dim=1)
        concat_feature = self.channel_cat(concat_feature)
        return concat_feature