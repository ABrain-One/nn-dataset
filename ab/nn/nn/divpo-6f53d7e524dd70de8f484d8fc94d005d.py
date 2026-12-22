import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = lambda x: x

    def forward(self, x):
        residual = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_shapes(in_shape, out_shape, prm):
    return (in_shape[1],) + out_shape

def get_block_combinations():
    return [
        [ResidualBlock],
        [ResidualBlock, ResidualBlock],
        [ResidualBlock, ResidualBlock, ResidualBlock]
    ]

def get_hyperparameters(prm):
    return {hp for hp in prm.keys() if hp in supported_hyperparameters()}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_block_sizes(block_combinations):
    sizes = set()
    for blocks in block_combinations:
        for block in blocks:
            sizes.add(block.__name__.split('Block')[0].lower())
    return sizes

def get_layer_sizes(sizes, in_channels):
    layer_sizes = []
    for size in sizes:
        if size == 'small':
            layer_sizes.append(64)
        elif size == 'medium':
            layer_sizes.extend([64, 128])
        elif size == 'large':
            layer_sizes.extend([64, 128, 256])
        elif size == 'xlarge':
            layer_sizes.extend([64, 128, 256, 512])
    layer_sizes = list(set(layer_sizes))
    if len(layer_sizes) == 0:
        layer_sizes.append(64)
    return layer_sizes

def get_block_combinations(layer_sizes):
    block_combinations = []
    for size in layer_sizes:
        block_combinations.extend([
            [ResidualBlock],
            [ResidualBlock, ResidualBlock],
            [ResidualBlock, ResidualBlock, ResidualBlock]
        ])
    return block_combinations

def get_block_class(name):
    if name == 'small':
        return ResidualBlock
    elif name == 'medium':
        return ResidualBlock
    elif name == 'large':
        return ResidualBlock
    elif name == 'xlarge':
        return ResidualBlock

def get_hyperparameters_and_block_combinations(prm):
    block_combinations = get_block_combinations(get_layer_sizes(get_block_sizes([[ResidualBlock]]), 32))
    return get_hyperparameters(prm), block_combinations

def get_random_hyperparameter():
    return 'lr'

def get_random_block_combination(block_combinations):
    return block_combinations[0]

def get_random_dropout():
    return 0.2

def get_random_block_class(block_classes):
    return block_classes[0]

def get_random_layer_size(layer_sizes):
    return layer_sizes[0]

def get_random_hyperparameter_value():
    return 0.01

def get_random_dropout_value():
    return 0.2

def get_random_block_class_name(block_class_names):
    return block_class_names[0]

def get_random_block_class_size(block_class_sizes):
    return block_class_sizes[0]

def get_random_block_class_channels(block_class_channels):
    return block_class_channels[0]

def get_random_block_class_stride(block_class_strides):
    return block_class_strides[0]

def get_random_block_class_out_channels(block_class_out_channels):
    return block_class_out_channels[0]

def get_random_block_class_kernel_size(block_class_kernel_sizes):
    return block_class_kernel_sizes[0]

def get_random_block_class_padding(block_class_paddings):
    return block_class