import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, n=3, 32-128
            # d=2, n=6, 128-256
            # d=3, n=9, 256-384
            # d=4, n=12, 384-512
            # Repeat and reduce channel numbers for parameter count
            nn.Sequential(
                # Stage 1: 32 -> 128
                InvertedResidual(32, 128, 1, 3, 1),
                InvertedResidual(128, 128, 2, 6, 2),
                # Stage 2: 128 -> 256
                InvertedResidual(128, 256, 2, 6, 3),
                InvertedResidual(256, 256, 2, 6, 3),
                # Stage 3: 256 -> 384
                InvertedResidual(256, 384, 2, 6, 4),
                InvertedResidual(384, 384, 2, 6, 4),
                InvertedResidual(384, 384, 2, 6, 4),
                # Stage 4: 384 -> 512
                InvertedResidual(384, 512, 2, 6, 4),
                InvertedResidual(512, 512, 2, 6, 4),
                InvertedResidual(512, 512, 2, 6, 4),
            ),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(4096, num_classes)
        )
        self.to(device)
        self._criteria = (
            nn.CrossEntropyLoss().to(device),
            nn.KLDivLoss().to(device)
        )
        self._optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.eval()
        self._optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self._optimizer.zero_grad()
            outputs = self(inputs)
            loss = self._criteria[0](outputs, labels)
            kl_loss = self._criteria[1](outputs.softmax(dim=1), labels.float().unsqueeze(1))
            loss += 0.1 * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self._optimizer.step()

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, n, expansion):
        super().__init__()
        self.identity = stride == 1 and in_channels == out_channels
        hidden_dim = round(in_channels * expansion)
        layers = []
        layers.append(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
        )
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        )
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        )
        layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.identity:
            return x + self.conv(x)
        else:
            return self.conv(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}