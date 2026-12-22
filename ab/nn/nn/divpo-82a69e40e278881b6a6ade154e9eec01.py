import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def _make_divisible(v, divisor=8, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_residual = self.stride == 1 and in_channels == out_channels

        if expand_ratio != 1:
            hidden_dim = _make_divisible(in_channels * expand_ratio)
            self.conv1 = nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False)
            self.bn1 = nn.BatchNorm2d(hidden_dim)
            self.act1 = nn.ReLU6(inplace=True)
        else:
            self.conv1 = nn.Sequential()
            self.bn1 = nn.Sequential()
            self.act1 = nn.Sequential()

        self.conv2 = nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels,
                               out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if self.use_residual:
            return x + self.act1(self.bn2(self.conv2(self.bn1(self.conv1(x)))))
        else:
            return self.act1(self.bn2(self.conv2(self.bn1(self.conv1(x)))))


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.blocks = nn.Sequential(
            Block(32, 32, 1, 1),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 2, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 2, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 2, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),
            Block(32, 32, 2, 6)
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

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