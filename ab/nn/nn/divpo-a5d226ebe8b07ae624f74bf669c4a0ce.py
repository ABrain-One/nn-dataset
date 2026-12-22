import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.use_res_connect = stride == 1 and in_channels == out_channels

        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.use_res_connect:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.use_res_connect:
            out = out + residual
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=6)
        self.layer2 = self._make_layer(32, 32, 3, 1, 2)
        self.layer3 = Block(32, 64, 2, 6)
        self.layer4 = self._make_layer(64, 64, 3, 1, 2)
        self.layer5 = Block(64, 128, 2, 6)
        self.layer6 = self._make_layer(128, 128, 3, 1, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_groups):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion=6))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, expansion=6))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
        return get_flops(self, tuple(in_shape for in_shape in [(3, 32, 32), (3, 32, 32), (3, 32, 32)]))

def get_flops(model, input_size):
    flops = 0
    for layer in model.children():
        if isinstance(layer, (nn.Conv2d, Block)):
            k, s, p = layer.kernel_size, layer.stride, layer.padding
            if isinstance(layer, Block):
                flops += layer.out_channels * layer.in_channels * k[0] * k[1] * s[0] * s[1]
            else:
                flops += layer.out_channels * layer.in_channels * k[0] * k[1]
            flops += layer.out_channels * (abs(s[0] * s[1] * (input_size[2] - (k[0] - 1) - 2 * p) + 1) * abs(s[1] * (input_size[3] - (k[1] - 1) - 2 * p) + 1))
        elif isinstance(layer, (nn.Linear, nn.BatchNorm2d)):
            flops += layer.in_features * layer.out_features
        elif isinstance(layer, nn.ReLU):
            flops += layer.in_features
        input_size = (layer.out_channels, input_size[1] // s[0], input_size[2] // s[1], input_size[3] // s[1])
    return flops