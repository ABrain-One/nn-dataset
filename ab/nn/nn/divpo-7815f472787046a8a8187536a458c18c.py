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
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. block(in_channels, mid_channels, 3, 1, 1),
            # ... (repeat the above block pattern for 5-7 times)
            # No skip connections (no stride > 1 convs)
            # All mid_channels <= 32
            # All 3x3 convs, no 1x1 punch
            # Use project=True in the last block to make mid_channels * 2 >= 32

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.045),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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

# Edge-friendly block (invertible for channel/kernel size reduction):
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.project = (in_channels == out_channels) and (stride == 1)

        hidden_channels = mid_channels * expand_ratio
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU(inplace=True)

        if not self.project:
            self.conv4 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            self.bn4 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if self.project:
            residual = x
        else:
            residual = x
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.act1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.act1(x)

        x = self.conv3(x)
        x = self.bn3(x)

        if not self.project:
            residual = self.conv4(residual)
            residual = self.bn4(residual)

        x = x + residual
        x = self.act2(x)
        return x