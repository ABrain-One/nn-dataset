import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                ConvBlock(
                    in_channels, hidden_dim, kernel_size=1, norm_layer=nn.BatchNorm2d
                )
            )
        layers.extend(
            [
                ConvBlock(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    expand_padding=(3, 3) if expand_ratio != 1 else (2, 2),
                    norm_layer=nn.BatchNorm2d,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                ConvBlock(
                    hidden_dim, out_channels, kernel_size=1, norm_layer=None, activation_layer=None
                ),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        expand_padding=None,
        activation_layer=nn.ReLU6,
        norm_layer=nn.BatchNorm2d,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        if expand_padding:
            padding = (padding, padding)

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=not norm_layer,
            )
        ]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if activation_layer is not None:
            layers.append(activation_layer(inplace=True))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            ConvBlock(
                in_channels,
                32,
                kernel_size=3,
                stride=2,
                expand_padding=(3, 3),
                activation_layer=nn.ReLU6,
                norm_layer=None,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            ConvBlock(
                32,
                32,
                kernel_size=3,
                stride=1,
                expand_padding=(2, 2),
                activation_layer=nn.ReLU6,
                norm_layer=None,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            ConvBlock(
                32,
                64,
                kernel_size=3,
                stride=2,
                expand_padding=(3, 3),
                activation_layer=nn.ReLU6,
                norm_layer=nn.BatchNorm2d,
            ),
            InvertedResidual(64, 64, stride=1, expand_ratio=6),
            InvertedResidual(64, 64, stride=1, expand_ratio=6),
            InvertedResidual(64, 128, stride=2, expand_ratio=6),
            InvertedResidual(128, 128, stride=1, expand_ratio=6),
            InvertedResidual(128, 128, stride=1, expand_ratio=6),
            InvertedResidual(128, 256, stride=2, expand_ratio=6),
            InvertedResidual(256, 256, stride=1, expand_ratio=6),
            InvertedResidual(256, 256, stride=1, expand_ratio=6),
            ConvBlock(
                256,
                512,
                kernel_size=3,
                stride=2,
                expand_padding=(3, 3),
                activation_layer=nn.ReLU6,
                norm_layer=nn.BatchNorm2d,
            ),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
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