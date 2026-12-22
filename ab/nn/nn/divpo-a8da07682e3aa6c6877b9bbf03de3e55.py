import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(
                    in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False
                )
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend(
            [
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.momentum = prm["momentum"]
        self.learning_rate = prm["lr"]
        self.weight_decay = 0.0005
        self.dropout = 0.1

        self.build()

    def build(self):
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 64, 2, 4),
            InvertedResidual(64, 128, 1, 4),
            nn.MaxPool2d(2, 2),
        )
        self.features_dropout = nn.Dropout(p=self.dropout)
        self.fc = nn.Linear(128, self.num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.features_dropout(x)
        x = x.mean(dim=(2, 3))
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get("lr", 0.01),
            momentum=prm.get("momentum", 0.9),
            weight_decay=self.weight_decay,
        )

    def learn(self, train_data):
        self.train()
        for x, y in train_data:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            pred = self(x)
            loss = self.criteria[0](pred, y)
            loss.backward()
            self.optimizer.step()