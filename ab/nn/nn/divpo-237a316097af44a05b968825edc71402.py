import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.expansion = expansion

        self.conv1 = nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(out_channels * self.expansion)
        self.conv2 = nn.Conv2d(out_channels * self.expansion, out_channels * self.expansion, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)
        self.conv3 = nn.Conv2d(out_channels * self.expansion, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, padding=0),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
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
        return self.calculate_flops(self.stem)

    def calculate_flops(self, module):
        flops = 0
        for layer in module:
            if isinstance(layer, (nn.Conv2d, Block)):
                if isinstance(layer, Block):
                    flops += layer.expansion * layer.conv1.weight.numel() * 2
                    flops += layer.expansion * layer.bn1.running_mean.numel()
                    flops += layer.expansion * layer.bn1.running_var.numel()
                    flops += layer.expansion * layer.conv2.weight.numel() * 2
                    flops += layer.expansion * layer.bn2.running_mean.numel()
                    flops += layer.expansion * layer.bn2.running_var.numel()
                    flops += layer.expansion * layer.conv3.weight.numel() * 2
                    flops += layer.expansion * layer.bn3.running_mean.numel()
                    flops += layer.expansion * layer.bn3.running_var.numel()
                else:
                    flops += layer.weight.numel() * 2
                    flops += layer.bias.numel()
            elif isinstance(layer, (nn.BatchNorm2d, nn.ReLU)):
                continue
            flops += self.calculate_flops(layer)
        return flops

def supported_hyperparameters():
    return {'lr', 'momentum'}