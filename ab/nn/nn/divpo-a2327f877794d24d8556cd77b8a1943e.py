import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adhere to the specified input format
        self.num_classes = out_shape[0]
        self.features = self._make_layers([
            Block(self.in_channels, 64, stride=1),
            Block(64, 64, stride=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=1),
            Block(128, 128, stride=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, stride=1),
            Block(256, 256, stride=1),
            nn.MaxPool2d(2, 2),
            Block(256, 512, stride=1),
            Block(512, 512, stride=1),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
        ])
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layers(self, cfg):
        layers = []
        in_channels = self.in_channels
        for x in cfg:
            if isinstance(x, Block):
                layers += [x]
                in_channels = x.conv1.out_channels
            elif isinstance(x, nn.MaxPool2d):
                layers += [x]
            elif isinstance(x, nn.AdaptiveAvgPool2d):
                layers += [x]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)