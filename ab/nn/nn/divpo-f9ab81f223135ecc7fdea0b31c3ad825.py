import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 64, kernel_size=3, stride=2, padding=1),
            Block(64, 128, kernel_size=3, stride=2, padding=1),
            Block(128, 256, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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
    assert isinstance(shape, (list, tuple)), "must be a list or tuple, but got {}".format(type(shape))
    assert len(shape) == 4, "expected (N, C, H, W), but got shape {}".format(shape)
    assert shape[1] in [1, 3], "must be single-channel (C=1) or triple-channel (C=3)"

def create_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    model = Net(in_shape, out_shape, prm, device)
    # Total parameters
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert param_count <= 500000, "Total parameters {} exceed limit of 500000".format(param_count)
    return model