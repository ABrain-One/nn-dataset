import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1, has_proj=False):
        super().__init__()
        self.has_proj = has_proj
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False) if has_proj else nn.Identity()
        self.relu_final = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        proj = self.proj(identity)

        out += proj
        out = self.relu_final(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self._make_layers(prm)

    def _make_layers(self, prm):
        layers = []

        # First convolutional layer
        layers.append(nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3))
        layers.append(nn.BatchNorm2d(64))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        # Residual blocks
        layers.append(BottleneckBlock(64, 64, 256, stride=1, has_proj=True))
        layers.append(BottleneckBlock(256, 64, 256))
        layers.append(BottleneckBlock(256, 64, 256))

        layers.append(BottleneckBlock(256, 128, 512, stride=2, has_proj=True))
        layers.append(BottleneckBlock(512, 128, 512))
        layers.append(BottleneckBlock(512, 128, 512))
        layers.append(BottleneckBlock(512, 128, 512))

        layers.append(BottleneckBlock(512, 256, 1024, stride=2, has_proj=True))
        layers.append(BottleneckBlock(1024, 256, 1024))
        layers.append(BottleneckBlock(1024, 256, 1024))
        layers.append(BottleneckBlock(1024, 256, 1024))
        layers.append(BottleneckBlock(1024, 256, 1024))
        layers.append(BottleneckBlock(1024, 256, 1024))
        layers.append(BottleneckBlock(1024, 256, 1024))

        layers.append(BottleneckBlock(1024, 512, 2048, stride=2, has_proj=True))
        layers.append(BottleneckBlock(2048, 512, 2048))
        layers.append(BottleneckBlock(2048, 512, 2048))

        # Global average pooling and classifier
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.Flatten())
        layers.append(nn.Linear(2048, self.num_classes))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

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