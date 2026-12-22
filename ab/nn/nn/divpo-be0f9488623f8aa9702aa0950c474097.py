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
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))
            # ... repeat Block patterns above up to 5 times ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            # Dropout must be <= 0.5 for edge-friendly (if included in prm)
            (nn.Dropout(p=prm.get('dropout', 0.4)) if 'dropout' in prm else nn.Sequential()),
            nn.Linear(512, num_classes)
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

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

# Auto-generated helper class for an inverted residual block
class Block:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.expand_ratio = expand_ratio
        self._initialize()

    def _initialize(self):
        self.conv1 = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding, bias=False)
        self.bn1 = nn.BatchNorm2d(self.out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, self.kernel_size, stride=1, padding=self.padding, bias=False)
        self.bn2 = nn.BatchNorm2d(self.out_channels)

        if self.expand_ratio != 1:
            self.conv3 = nn.Conv2d(self.in_channels, self.out_channels, 1, stride=1, padding=0, bias=False)
            self.bn3 = nn.BatchNorm2d(self.out_channels)
        else:
            self.conv3 = None
            self.bn3 = None
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        if self.conv3 is not None:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.act1(out)

            out = self.conv2(out)
            out = self.bn2(out)

            identity = self.conv3(x)
            identity = self.bn3(identity)
        else:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.act1(out)

            out = self.conv2(out)
            out = self.bn2(out)

        out = out + identity
        out = self.act2(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}