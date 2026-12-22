import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Bottleneck residual block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.compress_c = nn.Conv2d(in_channels, out_channels // self.expansion, kernel_size=1, bias=False)
        self.compress_bn = nn.BatchNorm2d(out_channels // self.expansion)
        self.conv3x3 = nn.Conv2d(out_channels // self.expansion, out_channels // self.expansion, kernel_size=3, stride=stride, padding=1)
        self.bn3x3 = nn.BatchNorm2d(out_channels // self.expansion)
        self.decompress_c = nn.Conv2d(out_channels // self.expansion, out_channels, kernel_size=1, bias=False)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        else:
            self.skip = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.compress_c(x)
        out = self.compress_bn(out)
        out = self.relu(out)
        out = self.conv3x3(out)
        out = self.bn3x3(out)
        out = self.relu(out)
        out = self.decompress_c(out)
        out += self.skip(identity)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        stem_channels = 64
        # First layer takes in_channels from in_shape[1] if in_shape has 4 dimensions:
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(stem_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # Stack of residual blocks
        self.body = nn.Sequential(
            Bottleneck(stem_channels, 64, stride=1),  # type: ignore
            Bottleneck(64, 64),                      # type: ignore
            Bottleneck(64, 128, stride=2),           # type: ignore
            Bottleneck(128, 128),                     # type: ignore
            Bottleneck(128, 256, stride=2),          # type: ignore
            Bottleneck(256, 256),                    # type: ignore
            Bottleneck(256, 512, stride=2),          # type: ignore
            Bottleneck(512, 512)                      # type: ignore
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.body(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))  # global average pooling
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