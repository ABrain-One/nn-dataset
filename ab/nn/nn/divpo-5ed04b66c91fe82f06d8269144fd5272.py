import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self._create_layers(in_shape, prm)

    def _create_layers(self, in_shape, prm):
        in_channels = in_shape[1]
        stem_filter_num = 64
        stem_ksize = 3
        stem_stride = 1
        stem_pad = stem_ksize // 2

        # Create a stem
        self.stem = nn.Conv2d(in_channels=in_channels,
                              out_channels=stem_filter_num,
                              kernel_size=stem_ksize,
                              stride=stem_stride,
                              padding=stem_pad)

        # Create middle parts
        self.trunk = nn.Sequential(
            ResidualBlock(channels=stem_filter_num, repeat_times=1, mid_channels=64, stride=1),
            ResidualBlock(channels=64, repeat_times=1, mid_channels=128, stride=2),
            ResidualBlock(channels=128, repeat_times=4, mid_channels=256, stride=2),
            ResidualBlock(channels=256, repeat_times=6, mid_channels=512, stride=2),
            ResidualBlock(channels=512, repeat_times=1, mid_channels=1024, stride=1)
        )

        # Set final layers
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(in_features=1024, out_features=self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.trunk(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.head(x)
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


class ResidualBlock(nn.Module):
    def __init__(self, channels, repeat_times, mid_channels, stride):
        super(ResidualBlock, self).__init__()

        # First residual block with stride
        res_blocks = [
            Residual(
                channels=channels,
                mid_channels=mid_channels,
                stride=stride
            )
        ]

        # Rest of residual blocks without stride
        for _ in range(1, repeat_times):
            res_blocks.append(
                Residual(
                    channels=mid_channels,
                    mid_channels=mid_channels,
                    stride=1
                )
            )

        self.res_blocks = nn.Sequential(*res_blocks)

    def forward(self, x):
        return self.res_blocks(x)


class Residual(nn.Module):
    def __init__(self, channels, mid_channels, stride):
        super(Residual, self).__init__()
        self.channels_equalization = channels != mid_channels

        # To make channels equalized before adding shortcut
        if self.channels_equalization:
            self.project_shortcut = nn.Conv2d(
                in_channels=channels,
                out_channels=mid_channels,
                kernel_size=1,
                stride=stride,
            )

        self.conv_block = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=mid_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=mid_channels,
                out_channels=mid_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(mid_channels),
        )

    def forward(self, x):
        identity = x

        if self.channels_equalization:
            identity = self.project_shortcut(identity)

        x = self.conv_block(x)
        x += identity
        x = nn.functional.relu(x)

        return x