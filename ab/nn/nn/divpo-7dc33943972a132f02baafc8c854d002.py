import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.expansion = expansion

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * self.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * self.expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * self.expansion, in_channels * self.expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * self.expansion, bias=False),
            nn.BatchNorm2d(in_channels * self.expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * self.expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.relu = nn.ReLU6(inplace=True)

        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.bottleneck(x)
        out += self.skip(x)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.layer4 = self._make_layer(128, 256, 2, 2)

        self.classifier = nn.Sequential(
            nn.AvgPool2d(kernel_size=1, stride=1),
            nn.Conv2d(256, num_classes, kernel_size=1, bias=False)
        )

        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))

        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.classifier(x)
        return x[:, :, 0, 0]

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
        return get_flops(self, input_size=(32, 32, 3))

def get_flops(model, input_size):
    flops = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            _, _, height, width = input_size
            kernel_height, kernel_width = module.kernel_size
            out_channels, in_channels = module.out_channels, module.in_channels
            filters = out_channels * kernel_height * kernel_width * in_channels * height * width // (height * width)
            flops += filters * kernel_height * kernel_width
        elif isinstance(module, nn.AvgPool2d):
            _, _, height, width = flops / (module.kernel_size[0] * module.kernel_size[1])
    return flops

def supported_hyperparameters():
    return {'lr', 'momentum'}