import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_resnet_block = expansion != 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False) ,
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resnet_block:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Sequential()

    def forward(self, x):
        if self.use_resnet_block:
            out = self.conv(x)
            out += self.residual(x)
        else:
            out = self.conv(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),

            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = self._make_layer(64, 64, 3, 1, 8)
        self.layer2 = self._make_layer(64, 128, 3, 2, 8, expansion=6)
        self.layer3 = self._make_layer(128, 256, 3, 2, 8, expansion=6)
        self.layer4 = self._make_layer(256, 512, 3, 2, 8, expansion=6)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, block_count, stride, repeat, expansion=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        for _ in range(1, block_count):
            layers.append(Block(out_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    _complexity_theoretical = (nn.Conv2d, nn.ReLU, nn.MaxPool2d,
                               Block,
                               nn.BatchNorm2d,
                               nn.Linear,
                               nn.AdaptiveAvgPool2d,
                               nn.Flatten)
    def complexity_multiplier(self, _: dict) -> float:
        complexity = 0.0
        for layer in self._complexity_theoretical:
            if layer is nn.Conv2d:
                for k in self.stem.children():
                    if isinstance(k, layer):
                        complexity += k.weight.shape[0] * k.weight.shape[1] * k.weight.shape[2] * k.weight.shape[3]
            else:
                for k in self.stem.children():
                    if isinstance(k, layer):
                        complexity += k.weight.shape[0]
        return complexity
                                                                                                                      
    def get_stationary_complexity(self):
        complexity = self.complexity_multiplier({})
        parameters = self.count_parameters()
        return complexity * parameters

    def get_volatile_complexity(self):
        complexity = self.complexity_multiplier({})
        parameters = self.count_parameters()
        return complexity * parameters

    def get_working_set(self):
        complexity = self.complexity_multiplier({})
        parameters = self.count_parameters()
        return complexity * parameters