import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            Block(32, 32, 3, 1, 1, 0.2),
            Block(32, 64, 3, 2, 1, 0.3),
            Block(64, 64, 3, 1, 1, 0.4),
            Block(64, 128, 3, 2, 1, 0.5),
            Block(128, 128, 3, 1, 1, 0.6),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dropout):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

bind_keys = ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dropout']
print(bind_keys)

def tie_args(prm):
    return {
        'in_channels': prm.get('in_channels', 32),
        'out_channels': prm.get('out_channels', 64),
        'kernel_size': prm.get('kernel_size', 3),
        'stride': prm.get('stride', 1),
        'padding': prm.get('padding', 1),
        'dropout': prm.get('dropout', 0.0)
    }

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        args = tie_args(prm)
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, args['in_channels'], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(args['in_channels']),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            Block(args['in_channels'], args['out_channels'], args['kernel_size'], args['stride'], args['padding'], args['dropout']),
            Block(args['out_channels'], args['out_channels'], args['kernel_size'], args['stride'], args['padding'], args['dropout']),
            nn.MaxPool2d(2, 2),
            Block(args['out_channels'], args['out_channels'], args['kernel_size'], args['stride'], args['padding'], args['dropout']),
            Block(args['out_channels'], args['out_channels'], args['kernel_size'], args['stride'], args['padding'], args['dropout']),
            nn.MaxPool2d(2, 2),
            Block(args['out_channels'], args['out_channels'], args['kernel_size'], args['stride'], args['padding'], args['dropout']),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(args['out_channels'] * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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