import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=2
            # e.g. InvertedResidual(32, 32, 32, 1, 1)
            # ... repeat 5 times ...
            # Final projection to pointwise conv
            nn.Conv2d(32, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # Global average pooling and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Edge-friendly inverted residual block for mobileNetV2 style models
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        self._expand_conv = None
        self._depthwise_conv = None
        self._project_conv = None

        self._act1 = None
        self._inverted_residual = None
        self._act2 = None

        if expand_ratio != 1:
            self._expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels * expand_ratio),
                nn.ReLU(inplace=True)
            )

        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=kernel_size,
                      stride=stride, padding=kernel_size // 2, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU(inplace=True)
        )

        final_channels = in_channels * expand_ratio if expand_ratio > 1 else in_channels
        self._project_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            if self._expand_conv is not None:
                x = self._expand_conv(x)
            x = self._depthwise_conv(x)
            x = self._project_conv(x)
        else:
            if self._expand_conv is not None:
                x = self._expand_conv(x)
            x = self._depthwise_conv(x)
            x = self._project_conv(x)
        return x

# Build the complete network
def build_net(in_shape, out_shape, prm, device):
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            in_channels = in_shape[1]  # channels-first (C, H, W)
            num_classes = out_shape[0]  # number of target classes
            # First layer takes in_channels from in_shape[1]:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.layers = nn.Sequential(
                # Inverted residual blocks (define up to 5 as shown below)
                InvertedResidual(32, 32, 1, 1),
                InvertedResidual(32, 32, 1, 3, 3),
                InvertedResidual(32, 32, 1, 3, 3),
                InvertedResidual(32, 32, 1, 3, 3),
                InvertedResidual(32, 32, 1, 3, 3)
            )
            # Global average pooling and classifier
            self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
            self.classifier = nn.Linear(32 * 6 * 6, num_classes)

        def forward(self, x):
            x = self.stem(x)
            x = self.layers(x)
            x = self.avg_pool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x

    net = Net(in_shape, out_shape, prm, device)
    prm = prm or {}
    learning_rate = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0001)

    net.to(device)
    optimizer = torch.optim.SGD(
        net.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay
    )
    net.train_setup = lambda prm: setattr(net, 'optimizer', optimizer)
    net.learn = lambda train_data: net.train_setup({}) and train_one_epoch(net, train_data, optimizer)
    return net

def train_one_epoch(model, data_loader, optimizer):
    model.train()
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(model.device), targets.to(model.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, targets)
        loss.backward()
        optimizer.step()

# Example inverted residual block definition (for refactoring)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_