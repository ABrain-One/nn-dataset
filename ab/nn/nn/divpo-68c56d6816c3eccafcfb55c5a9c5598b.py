import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = round(in_channels * expand_ratio)
        self.expand_conv = nn.Conv2d(in_channels, hidden_dim, 1, 1, 0)
        self.bn = nn.BatchNorm2d(hidden_dim, momentum=0.99)
        self.act = nn.ReLU(inplace=True)

        self.depthwise_conv = nn.Conv2d(
            hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim)
        self.bn1 = nn.BatchNorm2d(hidden_dim, momentum=0.99)
        self.squeeze_excitation = nn.Identity()

        self.project_conv = nn.Conv2d(hidden_dim, out_channels, 1, 1, 0)
        self.bn_project = nn.BatchNorm2d(out_channels, momentum=0.99)

    def forward(self, x):
        if not self.use_res_connect:
            if self.stride == 1:
                residual = x

            x = self.expand_conv(x)
            x = self.bn(x)
            x = self.act(x)

            x = self.depthwise_conv(x)
            x = self.bn1(x)
            x = self.act(x)

            x = self.squeeze_excitation(x)

            x = self.project_conv(x)
            x = self.bn_project(x)

            if self.use_res_connect:
                x = x + residual

        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[-2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 1e-3)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.1)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        channels = [32, 16, 32]
        in_channels = self.in_channels
        layers = []
        for out_channels in channels:
            layers.append(
                InvertedResidual(
                    in_channels,
                    out_channels,
                    expand_ratio=4,
                    stride=1
                )
            )
            in_channels = out_channels
        self.channels = channels
        self._last_channels = channels[-1]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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