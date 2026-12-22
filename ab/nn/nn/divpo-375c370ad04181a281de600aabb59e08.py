import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.1)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.features_info[-1]['out_channels'], self.num_classes)

        self.total_params = sum(p.numel() for p in self.parameters())
        assert self.total_params <= 500000, f"Total parameters {self.total_params} exceed the limit {500000}"

    def build_features(self):
        # Define the first conv2d layer based on the input shape
        in_channels = self.in_channels
        self.features_info = []

        self.features_info.append(dict(
            type='channels-first',
            out_channels=32,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        ))

        layers = []
        layers.append(
            nn.Conv2d(in_channels, self.features_info[0]['out_channels'],
                      kernel_size=self.features_info[0]['kernel_size'],
                      stride=self.features_info[0]['stride'],
                      padding=self.features_info[0]['padding'],
                      bias=self.features_info[0]['bias'])
        )
        layers.append(nn.BatchNorm2d(self.features_info[0]['out_channels']))
        layers.append(nn.ReLU(inplace=True))

        layers.append(
            InvertedResidual(
                self.features_info[0]['out_channels'],
                self.features_info[0]['out_channels'],
                stride=1,
                expand_ratio=4
            )
        )

        self.features = nn.Sequential(*layers)
        return self.features

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=0.0005
        )

    def learn(self, train_data):
        self.train()
        for batch, (x, y) in enumerate(train_data):
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            preds = self(x)
            loss = self.criteria(preds, y)
            loss.backward()
            self.optimizer.step()