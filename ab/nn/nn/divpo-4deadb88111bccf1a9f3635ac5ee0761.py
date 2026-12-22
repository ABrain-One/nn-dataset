import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 512, stride=2),
            Block(512, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __add__(self, other):
        if isinstance(other, Block):
            return self.features + other
        return super().__add__(other)

def check_shape(shape):
    return len(shape) == 2 and shape[0] > 0 and shape[1] > 0

def validate_shape(prm, default=(3, 224, 224)):
    return prm.get('in_shape', default)

def parse_size(prm, default=224):
    shape = prm.get('size', default)
    if isinstance(shape, int):
        return [shape, shape]
    if check_shape(shape):
        return list(shape)
    return validate_shape(prm)

def get_padding(kernel_size):
    return (kernel_size - 1) // 2

def get_same_padding(kernel_size):
    return get_padding(kernel_size), get_padding(kernel_size)

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, onnx_compatible=False):
        super(SeparableConv2d, self).__init__()
        padding = get_same_padding(kernel_size) if padding is None else padding
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        if onnx_compatible:
            self.depthwise.bias = None

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, onnx_compatible=False):
        super(SeparableBlock, self).__init__()
        padding = get_same_padding(kernel_size) if padding is None else padding
        self.conv = SeparableConv2d(in_channels, out_channels, kernel_size, stride, padding, onnx_compatible)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class AttentionModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
        super(AttentionModule, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = SeparableConv2d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x += residual
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return ['lr', 'momentum']

def create_resnet_block(in_channels, out_channels, stride=1, onnx_compatible=False):
    block = nn.Sequential(
        SeparableBlock(in_channels, out_channels, stride=stride, onnx_compatible=onnx_compatible),
        SeparableBlock(out_channels, out_channels, onnx_compatible=onnx_compatible)
    )
    if stride != 1 or in_channels != out_channels:
        downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    else:
        downsample = None
    return ResidualBlock(block, downsample)

class ResidualBlock(nn.Module):
    def __init__(self, block, downsample=None):
        super(ResidualBlock, self).__init__()
        self.block = block
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.block(x)