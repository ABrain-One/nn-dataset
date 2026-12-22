import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.skip = nn.Sequential()
        if stride == 1 and in_channels == out_channels:
            self.skip = nn.Sequential(nn.BatchNorm2d(in_channels))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.skip:
            out += self.skip(x)
        return self.act(out)

    def fuse(self):
        # Fuse batch norm and convolution layers
        def _make_divisible(v, divisor=8, min_value=None):
            if min_value is None:
                min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            # Make sure that round down does not go down by more than 10%.
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v

        def _make_divisible_channels(v):
            return _make_divisible(v, divisor=8, min_value=32)

        def _fuse_conv_bn_act(conv, bn, act):
            fused_conv = (
                nn.Conv2d(
                    conv.in_channels,
                    _make_divisible_channels(bn.running_mean.shape[0]),
                    kernel_size=conv.kernel_size,
                    stride=conv.stride,
                    padding=conv.padding,
                    dilation=conv.dilation,
                    groups=conv.groups,
                    bias=True,
                )
            )
            with torch.no_grad():
                fused_conv.weight.copy_(conv.weight)
                if conv.bias is not None:
                    fused_conv.bias.copy_(conv.bias)
                bn_state_dict = bn.state_dict()
                eps = bn_state_dict["eps"]
                weight = bn_state_dict["weight"] / (bn_state_dict["running_var"] + eps).sqrt()
                bias = bn_state_dict["bias"] - bn_state_dict["running_mean"] * weight
                fused_conv.weight.mul_(weight[..., None, None])
                fused_conv.bias.copy_(bias)
            return fused_conv

        self.conv1 = _fuse_conv_bn_act(self.conv1, self.bn1, self.act)
        self.conv2 = self.conv2.to(self.conv1.weight.dtype)
        self.conv3 = _fuse_conv_bn_act(self.conv3, self.bn3, self.act)
        self.conv1 = nn.Sequential(
            self.conv1,
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        delattr(self, "bn1")
        delattr(self, "bn2")
        delattr(self, "bn3")
        delattr(self, "act")

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expansion=6),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1, expansion=6),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()

def compute_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train_one_epoch(model, criterion, data_loader, optimizer, device):
    model.train()
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True, as_nested_dict=False):
    input_size = (1, *input_size)
    input_tensor = torch.empty(input_size)
    model = model.to('cpu')

    flops, params = get_model_complexity_info(model, input_size)
    complexity = {'flops': flops, 'params': params}

    if as_strings:
        if 'flops' in complexity:
            complexity['flops'] = '{:.2f} M'.format(complexity['flops'] / 1e6)
        if 'params' in complexity:
            complexity['params'] = '{:.2f} K'.format(complexity['params'] / 1e3)