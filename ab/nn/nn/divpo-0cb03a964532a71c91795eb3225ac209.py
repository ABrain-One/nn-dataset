import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU6(inplace=True)(self.bottleneck(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=3),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2, expansion=4),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=2, expansion=6)
        )
        self.classifier = nn.Linear(128, num_classes)
        self._init_weights_he(in_shape[0] == 1, prm.get('momentum', 0.0) > 0.01)

    def forward(self, x):
        x = self.stem(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x).flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.0),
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

    def _init_weights_he(self, is_binary, is_sgd):
        if not is_binary:
            for m in self.modules():
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                    torch.nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                    if m.bias is not None:
                        torch.nn.init.zeros_(m.bias)
        for _ in range(2 if is_sgd else 1):
            for m in self.modules():
                if isinstance(m, Block):
                    for c in m.bottleneck.children():
                        if isinstance(c, nn.BatchNorm2d):
                            c.weight.data.fill_(1.0 if is_binary else 0.0)
                            c.bias.data.zero_()
                    if m.shortcut:
                        if isinstance(m.shortcut[0], nn.BatchNorm2d):
                            m.shortcut[0].weight.data.fill_(1.0 if is_binary else 0.0)
                            m.shortcut[0].bias.data.zero_()