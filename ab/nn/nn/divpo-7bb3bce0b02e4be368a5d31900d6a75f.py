import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # should be 3 for RGB
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.conv1_bn = nn.BatchNorm2d(32)
        self.fc1_bn = nn.BatchNorm1d(128)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv1_bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.fc1_bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_sample():
    return {'lr': 0.01, 'momentum': 0.9}

def get_volume(in_shape, layer_specs):
    channels_in = in_shape[1]
    for i, (name, args) in enumerate(layer_specs):
        if i == 0:
            height, width = in_shape[2], in_shape[3]
        else:
            height, width = args[0], args[1]
        if name == 'Conv2d':
            channels_in = args[0]
        if name == 'MaxPool2d':
            height //= args[0]
            width //= args[1]
        if name == 'AvgPool2d':
            height //= args[0]
            width //= args[1]
    return channels_in * height * width

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

def get_in_channels(in_channels, block_count):
    for _ in range(block_count):
        in_channels = block_count * 16
    return in_channels

def get_out_channels(in_channels):
    return int(in_channels * 1.33)

def get_block_specs(in_channels, block_count, block_depth):
    block_specs = []
    for _ in range(block_count):
        out_channels = get_out_channels(in_channels)
        block_specs.append(('Block', (in_channels, out_channels, 3, 1, 1)))
        in_channels = out_channels
    return block_specs

def get_block_names(block_specs):
    return [block_specs[i][0] for i in range(len(block_specs))]

def get_block_channels(block_specs):
    return [block_specs[i][1][0] for i in range(len(block_specs))]

def get_block_kernel_sizes(block_specs):
    return [block_specs[i][1][1] for i in range(len(block_specs))]

def get_block_strides(block_specs):
    return [block_specs[i][1][2] for i in range(len(block_specs))]

def get_block_paddings(block_specs):
    return [block_specs[i][1][3] for i in range(len(block_specs))]

def get_block_dropouts(block_specs):
    return [block_specs[i][1][4] for i in range(len(block_specs))]

def get_block_layer_specs(block_specs):
    return [(block_specs[i][0], block_specs[i][1]) for i in range(len(block_specs))]

def get_block_layer_specs_plus_one(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_two(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_three(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_four(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_five(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_six(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_seven(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs

def get_block_layer_specs_plus_eight(block_specs):
    layer_specs = get_block_layer_specs(block_specs)
    layer_specs.append(('MaxPool2d', (2, 2)))
    return layer_specs