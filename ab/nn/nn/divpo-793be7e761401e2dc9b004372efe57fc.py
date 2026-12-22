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
            # e.g. InvertedResidual(32, 32, 3, 1, 1, 1),
            # ... repeat 3-5 times with different combinations of input/output/expand/stride ...
            nn.Dropout(p=prm.get('dropout', 0.3)),
        )
        # Final pool and classifier
        self._avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)
        # Training setup
        self._loss_fn = nn.CrossEntropyLoss()
        self._learning_rate = prm['lr']
        self._momentum = prm['momentum']
        self._optimizer = None
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self._avg_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self._optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=0.0001
        )
        self.to(self.device)
        self.train()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self._optimizer.zero_grad()
            outputs = self(inputs)
            loss = self._loss_fn(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self._optimizer.step()

# Optional: helper blocks (if you need them and under parameter limit)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, out_stage):
        super().__init__()
        self.out_stage = out_stage
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self._expand_ratio = expand_ratio
        self._in_channels = in_channels * expand_ratio
        self._out_channels = out_channels if out_stage else in_channels
        self._kernel_size = kernel_size

        # Don't use nn.Sequential to avoid dispatch overhead.
        if expand_ratio != 1:
            self._conv1 = nn.Conv2d(self._in_channels, self._in_channels, kernel_size=1, bias=False)
            self._bn1 = nn.BatchNorm2d(self._in_channels)
        self._conv2 = nn.Conv2d(self._in_channels, self._out_channels, kernel_size, stride,
                                padding=(kernel__size-1)//2, groups=self._in_channels, bias=False)
        self._bn2 = nn.BatchNorm2d(self._out_channels)
        if not out_stage:
            self._conv3 = nn.Conv2d(self._out_channels, out_channels, kernel_size=1, bias=False)
            self._bn3 = nn.BatchNorm2d(out_channels)
        self._act = nn.ReLU(inplace=True)

        self._shortcut = (stride == 1 and in_channels == out_channels)

    def forward(self, x):
        if self._expand_ratio != 1:
            out = self._act(self._bn1(self._conv1(x)))
        else:
            out = x
        out = self._act(self._bn2(self._conv2(out)))
        if not self.out_stage:
            out = self._bn3(self._conv3(out))
        if self._shortcut:
            out = out + x
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}