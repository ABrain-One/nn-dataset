import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channels = in_channels * expansion
        self.identity = stride == 1 and in_channels == out_channels
        self.act = nn.Hardswish()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.Hardswish(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.identity:
            return x + self.block(x)
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(),
            Block(32, 32),
            Block(32, 32, 2),
            Block(32, 48, 1, 3),
            Block(48, 48, 2),
            Block(48, 56, 1, 3),
            Block(56, 56, 2),
            Block(56, 64, 1, 3),
            Block(64, 64, 2)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)
        self._init_weights_if_possible(prm)

    def _init_weights_if_possible(self, prm):
        if prm is not None and isinstance(prm.get('init_weights'), (int, float)):
            self._weight_scale = prm['init_weights']
        else:
            self._weight_scale = None

    def _init_weights(self, m: nn.Module):
        if not isinstance(m, nn.Linear):
            limit = 1.0 / 3 * (64 ** 0.5)
            if self._weight_scale:
                limit *= self._weight_scale
            nn.init.uniform_(m.weight, -limit, limit)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
        return self.classifier(x.view(-1, 64))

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