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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. Block(32, 32, 3, 1, 1), Block(32, 32, 3, 1, 1),
            # ... repeat Block and increasing channel counts:
            # Block(32, 64, 3, 2, 1),
            # Block(64, 128, 3, 2, 1),
            # ... up to max_depth or <= 500000 params
            # Final adaptive average pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(2048, num_classes)
        )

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# Optional: define an inverted residual block (for depth)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self._in_channels = in_channels
        self._out_channels = out_channels
        self._expand_ratio = expand_ratio

        if self._expand_ratio != 1:
            self._in_channels = in_channels * expand_ratio
            self.conv3 = nn.Conv2d(in_channels, self._in_channels, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(self._in_channels)
        else:
            self.conv3 = None
            self.bn3 = None

    def forward(self, x):
        if self._expand_ratio != 1:
            out = self.act(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.conv3 is not None:
                x = self.bn3(self.conv3(x))
            out = out + x
        else:
            out = self.act(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
        return out