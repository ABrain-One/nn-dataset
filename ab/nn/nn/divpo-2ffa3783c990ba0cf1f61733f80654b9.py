import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1)
        self.layer1 = Block(32, 32, stride=1)
        self.layer2 = Block(32, 64, stride=2)
        self.layer3 = nn.Sequential(
            Block(64, 64, stride=1),
            Block(64, 64, stride=1)
        )
        self.layer4 = Block(64, 128, stride=2)
        self.layer5 = nn.Sequential(
            Block(128, 128, stride=1),
            Block(128, 128, stride=1),
            Block(128, 128, stride=1)
        )
        self.layer6 = Block(128, 256, stride=2)
        self.features = nn.Sequential(
            self.stem,
            self.layer1,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer2,
            self.layer3,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer4,
            self.layer5,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer6,
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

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

    def __repr__(self):
        return f'Net(params={500000}, layers=[' \
            'Block(32->32), Block(32->64), 2xBlock(64->64), ' \
            'Block(64->128), 3xBlock(128->128), ' \
            'Block(128->256), AdaptivePool(6x6), ' \
            'Linear(256x6x6->{out_shape[0]})]}'

def check_module(module):
    module_type = type(module)
    if module_type not in (nn.Conv2d, nn.BatchNorm2d, nn.Linear, nn.ReLU):
        raise ValueError(f"Unexpected module type: {module_type}")
    if module_type in (nn.Conv2d, nn.Linear) and module.kernel_size != (1, 1):
        raise ValueError(f"Expected kernel_size to be (1, 1), but got {module.kernel_size}")
    if module_type == nn.Conv2d and module.groups != 1:
        raise ValueError(f"Expected groups to be 1, but got {module.groups}")

def validate_model(m: dict, in_shape: tuple, out_shape: tuple, prm: dict, device) -> bool:
    """Returns True if model can be built given the parameters."""
    try:
        net = Net(in_shape, out_shape, prm, device)
        for v in m.values():
            if not isinstance(v, list):
                v = [v]
            for item in v:
                check_module(item)
        net.stem = nn.Sequential(*check_module(net.stem))
        return True
    except (ValueError, TypeError) as e:
        print(f"Model building error: {e}")
        return False