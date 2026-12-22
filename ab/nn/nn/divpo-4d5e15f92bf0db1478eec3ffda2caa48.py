import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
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

        out = self.relu(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channels, se_ratio):
        super(SEModule, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, int(channels * se_ratio)),
            nn.ReLU(inplace=True),
            nn.Linear(int(channels * se_ratio), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        out = self.squeeze(x)
        out = out.view(b, c)
        out = self.excitation(out).view(b, c, 1, 1)
        return x * out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2)
        )
        self.layer1 = self._make_layer(128, 128, 3, 1, 1)
        self.layer2 = self._make_layer(128, 256, 3, 2, 1)
        self.layer3 = self._make_layer(256, 512, 3, 2, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_repeat):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride))
        for _ in range(1, num_repeat):
            layers.append(Block(out_channels, out_channels, expansion=6))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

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

    def get_complexity(self):
        return get_flops(self, input_size=(32, 3, 32, 32))

def get_flops(model, input_size):
    flops = FlopsCounter(input_size)
    flops.eval().apply(model)
    return flops.total()

class FlopsCounter(nn.Module):
    def __init__(self, input_size):
        super(FlopsCounter, self).__init__()
        self.input_size = input_size
        self.total_flops = 0

    def add_module(self, name, module):
        self.total_flops += self._compute_flops(module, self.input_size)

    def _compute_flops(self, module, input_size):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # FLOPS calculation for Conv2d and Linear layers
            kernel_ops = module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
            bias_ops = module.out_channels if module.bias is not None else 0
            total_ops = kernel_ops + bias_ops

            # Account for the input and output dimensions
            total_ops *= input_size[2] * input_size[3]
        elif isinstance(module, (nn.ReLU, nn.MaxPool2d)):
            # FLOPS calculation for ReLU and MaxPool2d layers
            total_ops = input_size[1] * input_size[2] * input_size[3]
        elif isinstance(module, nn.BatchNorm2d):
            # FLOPS calculation for BatchNorm2d layers
            total_ops = input_size[1] * input_size[2] * input_size[3]
        else:
            # Recursive call for other modules
            total_ops = sum(self._compute_flops(m, input_size) for m in module.children())

        return total_ops

    def forward(self, x):
        return x

    def apply(self, module):
        self.total_flops = 0
        self.input_size = (x.shape[1], x.shape[2], x.shape[3])
        module.apply(self)
        return self

    def total(self):
        return self.total_flops