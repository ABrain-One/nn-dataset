import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.residual = stride == 1 and in_channels == out_channels
        expanded_channels = in_channels * 6
        self.conv = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, expanded_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(expanded_channels, expanded_channels, 3, stride, 1, groups=expanded_channels, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(expanded_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.residual:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            InvertedResidual(32, 32, 1),
            InvertedResidual(32, 32, 2),
            InvertedResidual(32, 32, 1),
            InvertedResidual(32, 32, 2),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(32, out_shape[0])
        self.dropout = prm.get('dropout', 0.0)
        self.dropout_p = prm.get('dropout', 0.0)
        self.dropout_f = nn.Dropout(p=self.dropout_p)

        self.to(device)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.dropout_f(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr = prm.get('lr', 1e-3)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=lr, momentum=momentum)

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