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
            # e.g. block(in_channels, mid_channels, 3, 1, 1),
            #      block(mid_channels, out_channels, 3, 2, 1),
            # ... repeat blocks to total param count <= 500000 ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            # Dropout is optional and should be listed in supported_hyperparameters if used
            # nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        params = list(self.stem.parameters()) + list(self.layers.parameters())
        self.optimizer = torch.optim.SGD(
            params,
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
            self.optimizer.step()

# Optional: define an inverted residual block (e.g. for use in Net.__init__)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio

        self.block = nn.Sequential(
            # Pointwise convolution
            nn.Conv2d(in_channels, mid_channels * expand_ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise convolution
            nn.Conv2d(mid_channels * expand_ratio, mid_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=mid_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(mid_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Pointwise convolution
            nn.Conv2d(mid_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride == 2 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.expand_ratio != 1:
            out = self.block(x)
        else:
            out = x
        out = out + self.shortcut(x)
        return torch.nn.functional.relu6(out, inplace=True)