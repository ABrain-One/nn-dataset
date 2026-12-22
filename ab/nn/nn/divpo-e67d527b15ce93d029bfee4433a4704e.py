import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channel = in_channels * expansion
        self.conv1 = nn.Conv2d(in_channels, hidden_channel, 1, 1, 0)
        self.conv2 = nn.Conv2d(hidden_channel, hidden_channel, 3, stride, 1)
        self.conv3 = nn.Conv2d(hidden_channel, out_channels, 1, 1, 0)
        self.bn1 = nn.BatchNorm2d(hidden_channel)
        self.bn2 = nn.BatchNorm2d(hidden_channel)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, 2),
            Block(32, 32, 1),
            Block(32, 64, 2),
            Block(64, 64, 1),
            Block(64, 96, 2, 3),
            Block(96, 96, 1)
        )
        self.layer1 = nn.Sequential(
            Block(96, 160, 2),
            Block(160, 160, 1)
        )
        self.layer2 = nn.Sequential(
            Block(160, 320, 2),
            Block(320, 320, 1)
        )
        self.layer3 = nn.Sequential(
            Block(320, 640, 2),
            Block(640, 640, 1)
        )
        self.layer4 = nn.Sequential(
            Block(640, 640, 2),
            Block(640, 640, 1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(640, num_classes)

        self._init_weights(self.stem)
        self._init_weights(self.layer1)
        self._init_weights(self.layer2)
        self._init_weights(self.layer3)
        self._init_weights(self.layer4)
        self._init_weights(self.classifier)

    def _init_weights(self, module):
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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