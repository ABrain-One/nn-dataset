import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEModule(out_channels, 16)
        self.skip = (in_channels == out_channels) and (stride == 1)
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)
        if self.skip:
            out = out + x
        return out

class SEModule(nn.Module):
    def __init__(self, channels, se_ratio):
        super(SEModule, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // se_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(channels // se_ratio),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // se_ratio, channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.se(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2, expansion=6),
            nn.Sequential(*[Block(64, 64, expansion=6) for _ in range(3)])
        )
        self.layer1 = Block(64, 128, stride=2, expansion=6)
        self.layer2 = nn.Sequential(
            Block(128, 256, stride=2, expansion=6),
            *([Block(256, 256, expansion=6) for _ in range(2)] )
        )
        self.layer3 = nn.Sequential(
            Block(256, 512, stride=2, expansion=6),
            *([Block(512, 512, expansion=6) for _ in range(2)] )
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
        return get_flops(self, tuple(in_shape[1:] for in_shape in self.input_shape))

def get_flops(model, input_size):
    flops = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            _, _, kH, kW = module.weight.size()
            # Include bias ops if they exist
            if module.bias is not None:
                flops += module.out_channels * module.in_channels * kH * kW
            else:
                flops += module.out_channels * module.in_channels * kH * kW - 1
        elif isinstance(module, nn.BatchNorm2d):
            flops += module.num_features * 2 - 1  # -1 to exclude affine ops
        elif isinstance(module, nn.ReLU):
            flops += module.in_channels - 1  # -1 to exclude ReLU ops
        elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
            _, _, kH, kW = module.kernel_size
            flops += module.in_channels * kH * kW - 1
    # Include forward and backward passes
    flops *= 2
    # Include input and output transformations
    flops += input_size[0] * input_size[1] * 3 * 2  # input and output transformations
    return flops