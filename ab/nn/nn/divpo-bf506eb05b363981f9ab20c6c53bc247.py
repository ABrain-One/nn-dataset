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
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the constraint
        self.out_channels = (32, 32, 64)
        self.block_sizes = (1, 1, 1)
        self.num_classes = out_shape[0]
        self.dropout = prm.get('dropout', 0.3)

        self.conv1 = Block(self.in_channels, self.out_channels[0])
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block1 = self._make_block(self.out_channels[0], self.out_channels[1], self.block_sizes[0])

        self.conv2 = Block(self.out_channels[1], self.out_channels[1], stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = self._make_block(self.out_channels[1], self.out_channels[2], self.block_sizes[1])

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.fc1 = nn.Linear(self.out_channels[2] * 6 * 6, 4096)
        self.dropout1 = nn.Dropout(p=self.dropout)
        self.fc2 = nn.Linear(4096, self.num_classes)

    def _make_block(self, in_channels, out_channels, block_sizes):
        layers = []
        for i in range(block_sizes):
            layers.append(Block(in_channels, out_channels))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.block1(x)

        x = self.conv2(x)
        x = self.pool2(x)
        x = self.block2(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        x = self.dropout1(x)
        x = self.fc1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Hyperparameters used in training: lr, momentum