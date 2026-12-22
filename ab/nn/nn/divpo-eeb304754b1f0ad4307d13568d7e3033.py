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
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))
            # ... repeat blocks to total 50 ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            # Dropout (use prm.get('dropout', 0.0) if you list it in supported_hyperparameters)
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes)
        )
        # Parameters should not exceed 500000

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Helper block (invertible residual block):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, pad, exp_size):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, exp_size, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(exp_size)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(exp_size, exp_size, kernel_size=kernel_size, stride=stride, padding=pad, groups=exp_size, bias=False)
        self.bn2 = nn.BatchNorm2d(exp_size)
        self.conv3 = nn.Conv2d(exp_size, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.skip = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))
        self._out_channels = out_channels

    def forward(self, x):
        z = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        if x.shape == z.shape:
            x = x + z
        return x