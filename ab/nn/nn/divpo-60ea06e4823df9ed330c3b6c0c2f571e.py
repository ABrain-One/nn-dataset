import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = Block(in_shape[1], 32, kernel_size=3, padding=1)
        self.layer1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(32, 64, stride=2),
            Block(64, 64)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.layer5 = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(6 * 6 * 256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, 100)
        )
        self.classifier = nn.Linear(100, int(out_shape[0]))
        self.to(device)

        self.criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        self.optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __next_block_size(self, n):
        return n if n % 2 == 0 else n + 1

    def __next_channels(self, n):
        return self.__next_block_size(n) * 2

    def __create_next_layers(self, in_channels, out_channels, kernel_size, num_blocks, dropout, stride=1):
        layers = []
        for _ in range(num_blocks):
            layers.append(Block(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, stride=stride if _ == 0 else 1))
            in_channels = out_channels
            out_channels = self.__next_channels(out_channels)
        layers.append(nn.Dropout(p=dropout))
        return layers

    def __create_next_stem(self, in_channels, out_channels, kernel_size, num_blocks, dropout):
        layers = [Block(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)]
        for _ in range(num_blocks):
            layers.append(Block(out_channels, out_channels, kernel_size=3, padding=1))
        layers.append(nn.Dropout(p=dropout))
        return layers

    def __create_next_block(self, in_channels, out_channels, kernel_size, num_blocks, dropout, stride=1):
        layers = [Block(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, stride=stride)]
        for _ in range(num_blocks):
            layers.append(Block(out_channels, out_channels, kernel_size=3, padding=1))
        layers.append(nn.Dropout(p=dropout))
        return layers

    def _generate_next_architecture(self):
        self.stem = self.__create_next_stem(self.stem[-1].bn.running_mean.shape[0], 32, 3, 2, prm.get('dropout', 0.5))
        self.layer1 = nn.Sequential(*self.__create_next_layers(self.layer1[-1].bn.running_mean.shape[0], 32, 3, 2, prm.get('dropout', 0.5)))
        self.layer2 = nn.Sequential(*self.__create_next_block(self.layer2[-1].bn.running_mean.shape[0], 64, 3, 2, prm.get('dropout', 0.5)))
        self.layer3 = nn.Sequential(*self.__create_next_layers(self.layer3[-1].bn.running_mean.shape[0], 128, 3, 2, prm.get('dropout', 0.5)))
        self.layer4 = nn.Sequential(*self.__create_next_block(self.layer4[-1].bn.running_mean.shape[0], 256, 3, 2, prm.get('dropout', 0.5)))
        self.layer5 = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(6 * 6 * 256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, 100),
            nn.ReLU(inplace=True)
        )
        self.classifier = nn.Linear(100, int(out_shape[0]))

    def __repr__(self):
        return "EdgeFriendlyNet"

def supported_hyperparameters():
    return {'lr', 'momentum'}