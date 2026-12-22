import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2 if 'dropout' in prm else 0.1),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

bounds = {
    "min_width": 2,
    "min_height": 2,
    "max_width": 8,
    "max_height": 8
}
in_shape = (3, 32, 32)  # channels-first (C, H, W)
out_shape = (10,)
prm = {"lr": 0.01, "momentum": 0.9}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_shape_and_resolve(in_channels, label):
    if isinstance(in_channels, tuple):
        if label == 'stem':
            return in_channels[1]
        elif label == 'downsample':
            return in_channels[2]
    return in_channels

def compute_out_channels(in_channels, stem_out, downsample_in, downsample_out, block_idx):
    if isinstance(in_channels, tuple):
        return in_channels[block_idx]
    return in_channels

def compute_block_size(in_channels, block_idx, downsample):
    block_size = [in_channels, in_channels * 2, 64] if block_idx == 0 else [in_channels * 2, in_channels * 4, 64]
    if downsample:
        return [downsample_in, downsample_out, 64]
    return block_size

def build_block_group(in_channels, stem_out, downsample_in, downsample_out, block_idx, downsample, prm):
    block_size = compute_block_size(in_channels, block_idx, downsample)
    block_group = []
    for _ in range(2):
        block_group.append(
            Net.Block(
                in_channels=block_size[0],
                out_channels=block_size[1],
                stride=block_size[2],
                downsample=nn.Sequential(
                    nn.Conv2d(block_size[0], block_size[1], kernel_size=1, stride=block_size[2], bias=False),
                    nn.BatchNorm2d(block_size[1])
                ) if downsample else None
            )
        )
        in_channels = block_size[1]
    return nn.Sequential(*block_group)

def get_layer_shape(layer, in_shape):
    try:
        with torch.no_grad():
            return layer(torch.empty(1, *in_shape)).shape[1:]
    except Exception:
        return in_shape[1:]

def get_layer_out_channels(layer, in_channels):
    if isinstance(layer, nn.Sequential):
        for child in layer:
            if isinstance(child, nn.Conv2d):
                return child.out_channels
    elif isinstance(layer, nn.Conv2d):
        return layer.out_channels
    return in_channels

def get_layer_groups(layer, in_channels):
    if isinstance(layer, nn.Sequential):
        return layer, in_channels
    return layer, get_layer_out_channels(layer, in_channels)

def prune_layers(layer_groups, in_channels, out_channels, width, height, min_channels, max_channels, min_width, max_width, min_height, max_height, layer_count):
    layer_idx = 0
    while layer_idx < layer_count:
        layer, in_channels = layer_groups[layer_idx]
        out_channels = get_layer_out_channels(layer, in_channels)

        if isinstance(layer, nn.MaxPool2d):
            width = max(min_width, int(width / layer.kernel_size[0]))
            height = max(min_height, int(height / layer.kernel_size[0]))
            layer_idx += 1
        elif isinstance(layer, nn.Conv2d):
            out_channels = min(max_channels, int(in_channels * layer.out_channels / in_channels))
            out_channels = max(min_channels, out_channels)

            width = max(min_width, int(width * layer.kernel_size[0] / layer.stride[0]))
            height = max(min_height, int(height * layer.kernel_size[1] / layer.stride[1]))

            width = min(max_width, width)
            height = min(max_height, height)

            layer.out_channels = out_channels
            layer.kernel_size = (int(layer.kernel_size[0] / (layer.stride[0] if layer.stride[0] > 1 else 1)),
                                 int(layer.kernel_size[1] / (layer.stride[1] if layer.stride[1] > 1 else 1)))
            layer.stride = (int(layer.stride[0] / (layer.kernel_size[0] / layer.kernel_size[0])),
                            int(layer.stride[1] / (layer.kernel_size[1] / layer.kernel_size[1])))

            layer_idx += 1
        elif isinstance(layer, (nn.BatchNorm2d, nn.GroupNorm)):
            layer_idx += 1
        else:
            raise ValueError(f"Unsupported layer type: {type(layer)}")

        if layer_idx == layer_count:
            break

        next_in_channels = get