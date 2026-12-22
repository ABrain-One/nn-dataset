import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            # expand
            layers.append(nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ))
        layers.extend([
            # depthwise
            nn.Sequential(
                nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels,
                          hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ),
            # project
            nn.Sequential(
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem_channels = 32
        self.stem_blocks = 2
        self.inverted_residual_block_config = [
            # t, c, n, s
            [6, 16, 2, 2],
            [4, 24, 2, 2],
            [3, 32, 3, 2],
            [3, 64, 4, 2],
            [3, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1]
        ]
        self.last_channels = 32
        self.last_kernel_size = 3
        self.last_p = 0.3
        self.dropout = prm.get('dropout', 0.3)
        in_channels = in_shape[1]
        self.project_stem = nn.Sequential(
            nn.Conv2d(in_channels, self.stem_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU6(inplace=True)
        )
        inverted_residuals = []
        for t, c, n, s in self.inverted_residual_block_config:
            inverted_residuals.extend(
                [InvertedResidual(self.last_channels, c, s, expand_ratio=t)] +
                [InvertedResidual(c, c, 1, expand_ratio=t)] * (n - 1)
            )
            self.last_channels = c
        self.inverted_residual = nn.Sequential(*inverted_residuals)
        self.classifier = nn.Linear(self.last_channels, out_shape[0])

    def forward(self, x):
        x = self.project_stem(x)
        x = self.inverted_residual(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        return self.classifier(x.flatten(1))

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