import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio

        hidden_channels = int(round(in_channels * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1,
                          stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_channels))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_channels, hidden_channels,
                      kernel_size=3, stride=stride,
                      padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1,
                      stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class EfficientNet(nn.Module):
    def __init__(self, config, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        num_classes = int(out_shape[0])
        channel_multipliers = config["channel_multipliers"]
        depth_multipliers = config["depth_multipliers"]
        block_types = config["block_types"]
        stem_size = round(32 * channel_multipliers[0])
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_size, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_size),
            nn.ReLU6(inplace=True),
        )
        blocks = []
        in_channels = stem_size
        for idx, (channel_mult, depth_mult, block_type) in enumerate(
                zip(channel_multipliers, depth_multipliers, block_types), start=1):
            num_blocks = int(round(depth_mult * 8))
            out_channels = round(in_channels * channel_mult)
            blocks.append(block_type(in_channels, out_channels, 2))
            for _ in range(num_blocks - 1):
                blocks.append(block_type(out_channels, out_channels, 1))
            in_channels = out_channels

        self.blocks = nn.Sequential(*blocks)
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        expand_ratio = 4
        self.inverted_residual = InvertedResidual(in_channels, out_channels, stride, expand_ratio)

    def forward(self, x):
        return self.inverted_residual(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        # EfficientNet-lite (channel_multipliers=[1, 2, 4, 4], depth_multipliers=[1, 2, 3, 3])
        config = {
            "channel_multipliers": [1, 2, 4, 4],
            "depth_multipliers": [1, 2, 3, 3],
            "block_types": [
                lambda i, o, s: Block(i, o, s),
                lambda i, o, s: Block(i, o, s),
                lambda i, o, s: Block(i, o, s),
                lambda i, o, s: Block(i, o, s),
            ],
        }
        self.efficientnet_lite = EfficientNet(config, in_shape, out_shape, prm, device)

    def forward(self, x):
        x = self.efficientnet_lite(x)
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