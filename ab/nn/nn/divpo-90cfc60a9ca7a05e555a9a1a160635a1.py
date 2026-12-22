import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=False, drop_prob=0.0):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(drop_prob)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        if self.drop is not None:
            x = self.drop(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(in_channels, 32, 3, 1, 1, 1, 1, False, prm.get('dropout', 0.0)),
            Block(32, 32, 3, 1, 1, 1, 1, False, prm.get('dropout', 0.0)),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 3, 1, 1, 1, 1, False, prm.get('dropout', 0.0)),
            Block(64, 64, 3, 1, 1, 1, 1, False, prm.get('dropout', 0.0)),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 3, 1, 1, 1, 1, False, prm.get('dropout', 0.0)),
            Block(128, 128, 3, 1, 1, 1, 1, False, prm.get('dropout', 0.0)),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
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