import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# This is the new, more efficient block design that should result in faster execution times.
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.identity = stride == 1 and in_channels == out_channels

        if expansion == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU6(inplace=True),
                nn.Conv2d(out_channels, out_channels * self.expand_ratio, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels * self.expand_ratio),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expand_ratio, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(out_channels * self.expand_ratio),
                nn.ReLU6(inplace=True),
                nn.Conv2d(out_channels * self.expand_ratio, out_channels * self.expand_ratio, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels * self.expand_ratio),
                nn.ReLU6(inplace=True),
                nn.Conv2d(out_channels * self.expand_ratio, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        if self.identity:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        dropout = prm.get('dropout', 0.0)

        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(2, 2),
            Block(16, 16, 1, 4),
        )

        self.layer2 = nn.Sequential(
            Block(16, 32, 2, 4),
            Block(32, 32, 1, 4),
            nn.MaxPool2d(2, 2),
        )

        self.layer3 = nn.Sequential(
            Block(32, 64, 2, 4),
            Block(64, 64, 1, 4),
            Block(64, 64, 1, 4),
            nn.MaxPool2d(2, 2),
        )

        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.mean(dim=(2, 3))  # global avg pool
        out = self.dropout(out)
        out = self.classifier(out)
        return out

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()