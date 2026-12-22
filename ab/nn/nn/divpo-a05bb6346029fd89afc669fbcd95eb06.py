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
            out += x
        out = self.relu(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            Block(32, 32),
            Block(32, 64, 2),
            Block(64, 64),
            Block(64, 128, 2),
            Block(128, 128),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = Block(128, 256, 2, 6)
        self.layer2 = Block(256, 512, 2, 6)
        self.layer3 = Block(512, 1024, 2, 6)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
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

    def get_complexity(self):
        return get_linear_complexity(self, (32, 32))

def get_linear_complexity(module, input_size):
    module.eval()
    if isinstance(module, (nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
        k, s, p = module.kernel_size, module.stride, module.padding
        if isinstance(k, tuple):
            k = k[0]
        if isinstance(s, tuple):
            s = s[0]
        if isinstance(p, tuple):
            p = p[0]
        ds = ((input_size[0] - k + 2 * p) / s) + 1
        dc = ((input_size[1] - k + 2 * p) / s) + 1
        input_size = (int(ds), int(dc))
    w = module.weight.data
    if isinstance(module, nn.Conv2d):
        flops = w.nelement() * input_size[0]
        if module.bias is not None:
            flops += module.bias.nelement()
        return flops
    if isinstance(module, nn.Linear):
        flops = w.nelement()
        if module.bias is not None:
            flops += module.bias.nelement()
        return flops
    child_complexity = sum([get_linear_complexity(m, input_size) for m in module.children()])
    return child_complexity