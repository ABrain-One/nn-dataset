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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.Dropout(p=prm.get('dropout', 0.3))
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Single-value for the first time-step output.
class LinearUnit(nn.Module):
    def __init__(self, in_features, out_features):
        super(LinearUnit, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x.flatten(1))

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super(Block, self).__init__()
        hidden_dim = out_channels * expansion
        self.identity = stride == 1 and in_channels == out_channels

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.identity:
            return x + self.conv3(self.conv2(self.conv1(x)))
        else:
            return self.conv3(self.conv2(self.conv1(x)))

def supported_hyperparameters():
    return {'lr', 'momentum'}

def make_divisible(v, divisor=8, min_value=None, round_limit=0.9):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < round_limit * v:
        new_v += divisor
    return new_v

def calculate_repeats(block_args, depth_multiplier):
    # Returns a list of kernel sizes, repeats, and input filters based
    # on a set of block arguments.
    blocks = []
    for block_arg in block_args:
        # Expand channels based on depth multiplier.
        out_filters = make_divisible(block_arg['out_filters'] * depth_multiplier)
        if not block_arg['se_ratio'] is None:
            out_filters = make_divisible(block_arg['out_filters'] * depth_multiplier / block_arg['se_ratio'])
        num_repeat = block_arg['repeat']
        kernel_size = block_arg['kernel_size']
        stride = block_arg['stride']
        expansion = block_arg['expansion']
        # Add block repeater
        blocks.append((kernel_size, num_repeat, out_filters, stride, expansion))
    return blocks

def round_filters(filters, width_mult):
    """Round number of filters based on depth multiplier."""
    return make_divisible(int(filters * width_mult), 8)

def round_repeats(repeats, depth_mult):
    """Round number of repeats based on depth multiplier."""
    return int(math.ceil(depth_mult * repeats))

def create_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = out_shape[0]

    # EfficientNet model
    model = nn.Sequential(
        nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.BatchNorm2d(32),
        nn.Dropout(p=prm.get('dropout', 0.3)),
        
        Block(32, 16, stride=1, expansion=1),
        Block(16, 24, stride=2, expansion=6),
        Block(24, 32, stride=2, expansion=6),
        Block(32, 64, stride=2, expansion=6),
        
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        LinearUnit(64 * 8 * 8, 1280),
        
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(1280, num_classes)
    )
    
    model = model.to(device)
    prm = {
        'lr': 0.01,
        'momentum': 0.9
    }
    
    return model

model = create_model((3, 32, 32), (10,), {})