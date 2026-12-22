import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels correctly
        num_classes = int(out_shape[0])  # Number of target classes
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.max_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.middle = nn.Sequential(
            Block(64, 64, stride=1, expansion=1, prm=prm),
            Block(64, 128, stride=2, expansion=4, prm=prm),
            Block(128, 256, stride=2, expansion=4, prm=prm),
            nn.Sequential(
                nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 1024, kernel_size=1, bias=False)
            )
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x)
        x = self.max_pool(x)
        x = self.middle(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, prm):
        super(Block, self).__init__()
        assert out_channels % expansion == 0
        mid_channels = out_channels // expansion
        self.use_shortcut = in_channels != out_channels or stride != 1
        self.shortcut = nn.Sequential()
        if self.use_shortcut:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.first = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, bias=False)
        self.first_bn = nn.BatchNorm2d(mid_channels)
        self.first_relu = nn.ReLU(True)
        self.second = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False)
        self.second_bn = nn.BatchNorm2d(mid_channels)
        self.second_relu = nn.ReLU(True)
        self.third = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.third_bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(True)

    def forward(self, x):
        identity = x
        out = self.first(x)
        out = self.first_bn(out)
        out = self.first_relu(out)
        out = self.second(out)
        out = self.second_bn(out)
        out = self.second_relu(out)
        out = self.third(out)
        out = self.third_bn(out)
        out += self.shortcut(identity)
        out = self.relu(out)
        return out