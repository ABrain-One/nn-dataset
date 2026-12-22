import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ConvBnRelu(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = ConvBnRelu(in_channels, 32, kernel_size=3, stride=1, padding=1)

        self.layer1 = ConvBnRelu(32, 32, kernel_size=3, stride=1, padding=1)
        self.layer2 = ConvBnRelu(32, 64, kernel_size=3, stride=2, padding=1)
        self.layer3 = ConvBnRelu(64, 128, kernel_size=3, stride=2, padding=1)

        self.layer4 = ConvBnRelu(128, 128, kernel_size=3, stride=1, padding=1)
        self.layer5 = ConvBnRelu(128, 128, kernel_size=3, stride=1, padding=1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self.optimizer = None
        self.criteria = (nn.CrossEntropyLoss().to(device),)

    def forward(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.layer4(x)
        x = self.layer5(x)

        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()


def check_shape(prm):
    return prm['lr'] > 0.001

def prm_filter(prm):
    if prm['lr'] > 0.001:
        prm['momentum'] = 0.9
    return prm

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm_filter(prm), device=device)
    model.learn(train_data)
    return model

def get_model():
    return train_setup