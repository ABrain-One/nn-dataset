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

            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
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
            return self.conv(x) + self.residual(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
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
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),

            Block(64, 64, expansion=6),
            Block(64, 64, expansion=6),
        )

        self.layer1 = self._make_layer(64, 128, 3, stride=2)
        self.layer2 = self._make_layer(128, 256, 3, stride=2)
        self.layer3 = self._make_layer(256, 512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))

        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

    def get_complexity(self):
        params = 0
        for layer in self.children():
            if isinstance(layer, nn.Conv2d):
                params += layer.weight.nelement()
            elif isinstance(layer, nn.BatchNorm2d):
                params += layer.weight.nelement() + layer.bias.nelement()
            elif isinstance(layer, Block):
                params += layer.conv[0].weight.nelement()
                if layer.residual[0].requires_grad:
                    params += layer.residual[0].weight.nelement() + layer.residual[0].bias.nelement()
        return params

    def prune(self, percent):
        total_params = self.get_complexity()
        params_to_remove = int(total_params * percent / 100)
        for layer in self.children():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, Block):
                if layer.conv[0].weight.nelement() <= params_to_remove:
                    layer.conv = nn.Sequential()
                    layer.expand_ratio = 0
                else:
                    c = layer.conv[0].weight.shape[1]
                    layer.conv[0].weight.data = layer.conv[0].weight.data[:-params_to_remove, :, :, :]
                    layer.out_channels = layer.conv[0].weight.shape[0]
            elif isinstance(layer, nn.BatchNorm2d):
                if layer.weight.nelement() <= params_to_remove:
                    layer.weight.data = torch.zeros_like(layer.weight.data)
                    layer.bias.data = torch.zeros_like(layer.bias.data)
                else:
                    layer.weight.data = layer.weight.data[:-params_to_remove]
                    layer.bias.data = layer.bias.data[:-params_to_remove]
            elif isinstance(layer, Block):
                if layer.residual[0].weight.nelement() <= params_to_remove:
                    layer.residual = nn.Sequential()
                else:
                    layer.residual[0].weight.data = layer.residual[0].weight.data[:-params_to_remove, :, :, :]
                    layer.residual[0].bias.data = layer.residual[0].bias.data[:-params_to_remove]
        self.get_complexity().clamp_max(500000)
        self._calc_complexity()
        self.prune = None