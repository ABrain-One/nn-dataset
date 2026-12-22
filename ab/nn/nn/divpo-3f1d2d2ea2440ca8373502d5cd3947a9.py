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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the constraint
        self.out_channels = [32, 64, 128]
        self.num_classes = int(out_shape[0])
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))

        self.stem = nn.Sequential(
            Block(self.in_channels, self.out_channels[0]),
            nn.MaxPool2d(2, 2),
            Block(self.out_channels[0], self.out_channels[0]),
            Block(self.out_channels[0], self.out_channels[0]),
            Block(self.out_channels[0], self.out_channels[0]),
            Block(self.out_channels[0], self.out_channels[0]),
            Block(self.out_channels[0], self.out_channels[1], stride=2),
            Block(self.out_channels[1], self.out_channels[1]),
            Block(self.out_channels[1], self.out_channels[1]),
            Block(self.out_channels[1], self.out_channels[1]),
            Block(self.out_channels[1], self.out_channels[1]),
            Block(self.out_channels[1], self.out_channels[2], stride=2),
            Block(self.out_channels[2], self.out_channels[2]),
            Block(self.out_channels[2], self.out_channels[2]),
            Block(self.out_channels[2], self.out_channels[2]),
            Block(self.out_channels[2], self.out_channels[2]),
            nn.MaxPool2d(2, 2)
        )

        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(self.out_channels[2] * 6 * 6, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
        x = x.flatten(1)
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
            weight_decay=prm.get('weight_decay', 0.0001)
        )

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