import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 128, kernel_size=3, stride=2, padding=1),
            Block(128, 256, kernel_size=3, stride=2, padding=1),
            Block(256, 512, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "SimpleCNN"

def check_shape(shape):
    assert isinstance(shape, tuple)
    assert len(shape) in (1, 3)
    assert isinstance(shape[0], int)
    if len(shape) == 3:
        assert shape[0] in {1, 3}

def validate_prm(prm):
    assert isinstance(prm, dict)
    assert all(isinstance(k, str) for k in prm.keys())
    assert all(isinstance(v, (int, float)) for v in prm.values())

def parse_size(size):
    assert isinstance(size, int)
    assert size % 2 == 1
    return size

def parse_filters(filters):
    assert isinstance(filters, int)
    assert filters % 8 == 0
    return filters

def parse_dropout(dropout):
    assert 0 <= dropout < 1
    return dropout

def supported_hyperparameters():
    return {'lr', 'momentum'}

def create_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    validate_prm(prm)
    size = parse_size(80)
    filters = parse_filters(32)
    dropout = parse_dropout(prm.get('dropout', 0.5))
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    weight_value = torch.nn.init.kaiming_uniform_(torch.empty(filters, size, size), mode='fan_in', nonlinearity='relu')
    for block in model.features:
        if isinstance(block, Block):
            block.conv.weight.data = weight_value
    return model