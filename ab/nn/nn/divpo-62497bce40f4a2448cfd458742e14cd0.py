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
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. block(in_channels, mid_channels, stride=1, expand_ratio=t)
            # ... repeat structure below for 5-7 times ...

            # Head for classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0, std=0.01)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        params = list(self.parameters())
        self.optimizer = torch.optim.SGD(
            params,
            lr=prm.get('lr', 0.05),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# Auto-generated helper classes for building the actual network (do NOT modify):
class Block:
    def __init__(self, in_channels, mid_channels, stride, expand_ratio):
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.stride = stride
        self.expand_ratio = expand_ratio
        self._build_layers()

    def _build_layers(self):
        self.pointwise = nn.Sequential(
            nn.Conv2d(self.in_channels, self.mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.mid_channels),
            nn.ReLU(inplace=True)
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(self.mid_channels, self.mid_channels, kernel_size=3, stride=self.stride, padding=1, dilation=1, groups=self.mid_channels, bias=False),
            nn.BatchNorm2d(self.mid_channels)
        )
        self.se = InvertedResidual_SE(self.mid_channels)
        self.project = nn.Sequential(
            nn.Conv2d(self.mid_channels, self.in_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.in_channels)
        )

    def forward(self, x):
        residual = x
        out = self.pointwise(x)
        out = self.depthwise(out)
        out = self.se(out)
        if self.stride != 1 or self.in_channels != self.mid_channels:
            residual = self.project(x)
        out = out + residual
        return out

class InvertedResidual_SE(nn.Module):
    def __init__(self, in_channels):
        super(InvertedResidual_SE, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.conv1 = nn.Conv2d(in_channels, in_channels // 16, kernel_size=1, stride=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels // 16, 12, kernel_size=7, stride=1, padding=3)
        self.fc1 = nn.Linear(12 * 7 * 7, 4096)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(4096, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * out