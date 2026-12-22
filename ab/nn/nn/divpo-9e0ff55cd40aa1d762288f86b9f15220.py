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

        self.use_resdiual = self.stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride, 1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_resdiual:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            Block(64, 64, 2),
            Block(64, 64, 1, 6),
            Block(64, 64, 1, 6),
            Block(64, 64, 1, 6),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            Block(128, 128, 2),
            Block(128, 128, 1, 6),
            Block(128, 128, 1, 6)
        )

        self.layer1 = self._make_layer(128, 256, 3, 1, 6, 2)
        self.layer2 = self._make_layer(256, 512, 3, 1, 6, 2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion, repeats):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        for i in range(1, repeats):
            layers.append(Block(out_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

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
        return get_flops(self, tuple(in_shape for in_shape in [(3, 32, 32), (32, 16, 16), (64, 8, 8)]))

def get_flops(model, input_size):
    flops = 0
    for layer in model.children():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            k, s, p = layer.kernel_size, layer.stride, layer.padding
            D_in, H_in, W_in = input_size[1], input_size[2], input_size[3]
            D_out, H_out, W_out = D_in, (H_in - k[0] + 2 * p[0]) // s[0] + 1, (W_in - k[1] + 2 * p[1]) // s[1] + 1
            flops += D_in * D_out * H_out * W_out * k[0] * k[1]
            input_size = (D_out, H_out, W_out)
        elif isinstance(layer, (nn.MaxPool2d)):
            k, s, p = layer.kernel_size, layer.stride, layer.padding
            D_in, H_in, W_in = input_size[1], input_size[2], input_size[3]
            D_out, H_out, W_out = D_in, (H_in - k[0] + 2 * p[0]) // s[0] + 1, (W_in - k[1] + 2 * p[1]) // s[1] + 1
            input_size = (D_out, H_out, W_out)
        elif isinstance(layer, (nn.Sequential)):
            flops += get_flops(layer, input_size)
    return flops