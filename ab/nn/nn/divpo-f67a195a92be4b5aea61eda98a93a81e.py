import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_resampling = stride != 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                )
            )

        layers.extend(
            [
                nn.Sequential(
                    nn.Conv2d(
                        hidden_dim if i == 0 else in_channels,
                        hidden_dim,
                        3,
                        stride if i == 0 else 1,
                        1 if i == 0 else (1 if expand_ratio == 1 else 2),
                        groups=hidden_dim if i == 0 else 1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
                for i in range(2)
            ]
        )

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_resampling:
            x = nn.functional.pad(x, [1, 1, 1, 1], mode="constant", value=0)
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        dropout = prm.get('dropout', 0.0)
        stem_size = 32

        layers = [
            nn.Sequential(
                nn.Conv2d(in_channels, stem_size, 3, 2, 1, bias=False),
                nn.BatchNorm2d(stem_size),
                nn.ReLU6(inplace=True),
                nn.MaxPool2d(2, 2, 0),
                InvertedResidual(stem_size, stem_size, 1, 2),
                InvertedResidual(stem_size, stem_size, 1, 2),
                InvertedResidual(stem_size, stem_size, 2, 2),
                InvertedResidual(stem_size, stem_size, 1, 2),
            ),
            nn.Dropout(p=dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(stem_size, num_classes),
        ]

        self.features = nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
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