import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())
    def __radd__(self, other):
        return sum(self.parameters()) + sum(other.parameters())
    def __len__(self):
        return sum(p.numel() for p in self.parameters())
    def __mul__(self, other):
        return sum(p.numel() * o for p, o in zip(self.parameters(), other))
    def __rmul__(self, other):
        return sum(p.numel() * o for p, o in zip(self.parameters(), other))
    def __truediv__(self, other):
        return sum(p.numel() / o for p, o in zip(self.parameters(), other))

def sizeof(obj):
    if torch.is_tensor(obj):
        return obj.element_size() * obj.nelement()
    elif isinstance(obj, nn.Module):
        return sum(sizeof(p) for p in obj.parameters())
    return sum(sizeof(o) for o in obj.values())

def check_size(model, avail_params):
    total_params = sizeof(model)
    if total_params > avail_params:
        # Remove lowest layers until we fit under the limit
        layers = list(model.children())
        while total_params > avail_params and len(layers) > 0:
            layer = layers.pop(0)
            for param in layer.parameters():
                param.requires_grad = False
            total_params = sizeof(model)
    return total_params <= avail_params

class TieredBlock(Block):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(TieredBlock, self).__init__(in_channels, out_channels, kernel_size, padding, stride)
        self.tiered_relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = super(TieredBlock, self).forward(x)
        x = self.tiered_relu(x)
        return x

    def extend(self, multiplier):
        out_channels = int(self.conv.out_channels * multiplier)
        self.conv = nn.Conv2d(self.conv.in_channels, out_channels, self.conv.kernel_size, self.conv.stride, self.conv.padding)
        self.bn = nn.BatchNorm2d(out_channels)

def round_to_multiple(x, base):
    return int(base * round(float(x) / base))

def create_model(in_shape, out_shape, prm, device):
    base_size = 64
    multiplier = 1.0
    prev_channels = in_shape[1]
    blocks = []
    for _ in range(4):
        block = TieredBlock(prev_channels, base_size, kernel_size=3, padding=1, stride=1)
        blocks.append(block)
        prev_channels = base_size
        multiplier *= prm.get('tiered_multiplier', 1.0)
        base_size = round_to_multiple(base_size * multiplier, 32)
        if not check_size(nn.Sequential(*blocks), 500000):
            break
    model = Net(in_shape, out_shape, prm, device)
    model.features = nn.Sequential(*blocks)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum', 'tiered_multiplier'}

def create_model(in_shape, out_shape, prm, device):
    base_size = 64
    multiplier = 1.0
    prev_channels = in_shape[1]
    blocks = []
    for _ in range(4):
        block = TieredBlock(prev_channels, base_size, kernel_size=3, padding=1, stride=1)
        blocks.append(block)
        prev_channels = base_size
        multiplier *= prm.get('tiered_multiplier', 1.0)
        base_size = round_to_multiple(base_size * multiplier, 32)
        if not check_size(nn.Sequential(*blocks), 500000):
            break
    model = Net(in_shape, out_shape, prm, device)
    model.features = nn.Sequential(*blocks)
    return model