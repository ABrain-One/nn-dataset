import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=2
            # e.g. InvertedResidual(32, 32, 32, 1, 1, 32, 1)
            # ... replace with your own block design ...

            nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=3
            # e.g. InvertedResidual(128, 128, 128, 1, 1, 128, 1)
            # ... replace with your own block design ...

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Inverted residual blocks
            # d=1, s=1, n=5, r=16, m=4
            # e.g. InvertedResidual(256, 256, 256, 1, 1, 256, 1)
            # ... replace with your own block design ...
        )
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# Helper class for inverted residual blocks (replace with your own design)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, expand_channels, stride, dilation, out_channels_expand, act_layer):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.act = act_layer

        self.conv1 = nn.Conv2d(in_channels, expand_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(expand_channels)

        self.dwconv = nn.Conv2d(expand_channels, expand_channels, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, groups=expand_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(expand_channels)

        self.conv2 = nn.Conv2d(expand_channels, out_channels_expand, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels_expand)

        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels_expand:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels_expand, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels_expand)
            )

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.dwconv(out)))
        out = self.bn3(self.conv2(out))
        out = out + self.shortcut(x) if self.stride == 1 else out
        return out