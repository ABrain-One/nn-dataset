import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise separable convolution block w/ optional batch norm. """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, dropout=0.0, use_batchnorm=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.batchnorm = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.batchnorm(x)
        x = self.dropout(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, kernel_size=3, stride=1, padding=1, dilation=1, groups=32, dropout=prm.get('dropout', 0.0), use_batchnorm=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, kernel_size=3, stride=1, padding=1, dilation=1, groups=32, dropout=prm.get('dropout', 0.0), use_batchnorm=True),
            Block(32, 64, kernel_size=3, stride=1, padding=1, dilation=1, groups=64, dropout=prm.get('dropout', 0.0), use_batchnorm=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        self.body = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1, groups=64, dropout=prm.get('dropout', 0.0), use_batchnorm=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(64, 64, kernel_size=3, stride=1, padding=1, dilation=1, groups=64, dropout=prm.get('dropout', 0.0), use_batchnorm=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.0)),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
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