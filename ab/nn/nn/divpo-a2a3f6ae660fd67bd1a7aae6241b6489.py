import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 64)
        self.layer2 = Block(64, 128, stride=2)
        self.layer3 = Block(128, 256, stride=2)
        self.layer4 = Block(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 512 * 6 * 6
        num_classes = int(out_shape[0])
        self.classifier = nn.Linear(in_channels, num_classes)
        self.criteria = nn.CrossEntropyLoss()

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __add__(self, other):
        return sum(p1.weight * p2.weight for p1, p2 in zip(self.parameters(), other.parameters()))

    def __radd__(self, other):
        return self.__add__(other)

    def __iadd__(self, other):
        for p1, p2 in zip(self.parameters(), other.parameters()):
            p1.weight += p2.weight
        return self

    def __sub__(self, other):
        return sum(p1.weight - p2.weight for p1, p2 in zip(self.parameters(), other.parameters()))

    def __rsub__(self, other):
        return self.__sub__(other)

    def __isub__(self, other):
        for p1, p2 in zip(self.parameters(), other.parameters()):
            p1.weight -= p2.weight
        return self

    def __mul__(self, other):
        return sum(p1.weight * p2.weight for p1, p2 in zip(self.parameters(), other.parameters()))

    def __rmul__(self, other):
        return self.__mul__(other)

    def __imul__(self, other):
        for p1, p2 in zip(self.parameters(), other.parameters()):
            p1.weight *= p2.weight
        return self

    def __truediv__(self, other):
        return sum(p1.weight / p2.weight for p1, p2 in zip(self.parameters(), other.parameters()))

    def __rtruediv__(self, other):
        return self.__truediv__(other)

    def __itruediv__(self, other):
        for p1, p2 in zip(self.parameters(), other.parameters()):
            p1.weight /= p2.weight
        return self