import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(64 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, int(out_shape[0])),
        )

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_pruning_techniques(self):
        return {'channel_pruning', 'uniform_pruning'}

    def supported_pruning_rates(self):
        return {0.3, 0.4, 0.5, 0.6}

    def supported_quantization_bits(self):
        return {8, 4}

    def supported_augmentations(self):
        return {'color', 'hflip', 'affine'}

    def supported_filters(self):
        return {
            'conv', 'pool', 'relu',
            'fc', 'dropout', 'bn',
            'maxpool', 'avgpool',
        }

    def supported_operations(self):
        return {
            'Conv2d', 'MaxPool2d', 'AvgPool2d',
            'Linear', 'ReLU', 'Dropout',
            'BatchNorm2d',
        }

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'] if 'lr' in prm else 0.025,
            momentum=prm['momentum'] if 'momentum' in prm else 0.9
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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