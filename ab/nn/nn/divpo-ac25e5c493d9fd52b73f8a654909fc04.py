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
            # d=1, n=3, 32-160-32
            # e.g. nn.Sequential(
            #     Block(32, 32, 1, 3, 1),
            #     Block(32, 160, 1, 3, 1),
            #     Block(160, 32, 1, 3, 1)
            # )
            # ... add more blocks to reach the parameter limit ...
            # Final adaptive average pooling and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        params = list(self.named_parameters())
        self.optimizer = torch.optim.SGD(
            params,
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

# Helper class (if needed for inverted residual blocks):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_redu):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.dwconv = nn.Conv2d(out_channels, out_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=out_channels * expand_ratio, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * expand_ratio)
        self.act2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_channels * expand_ratio, out_channels_redu, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels_redu)
        if stride == 2:
            self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.pool = None

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.dwconv(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.pool is not None:
            out = self.pool(out)
        return out