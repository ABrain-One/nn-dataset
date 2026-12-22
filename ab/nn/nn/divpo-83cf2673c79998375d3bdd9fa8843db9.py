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
            # e.g. InvertedResidual(32, 32, 3, 1, 1, 1),
            # ... (repeat the following block for the given parameter count)
            InvertedResidual(32, 32, 3, 1, 1, 1),
        )
        # Adaptive average pooling and fully connected layer
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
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

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, out_stage):
        super(InvertedResidual, self).__init__()
        self.out_stage = out_stage
        self.stride = stride
        self.conv = None
        self.bn1 = None
        self.act1 = None
        self.dwconv = None
        self.bn2 = None
        self.act2 = None
        self.se = None
        self.project = None

        self._expand_conv(in_channels, out_channels, expand_ratio)
        self._depthwise_conv(out_channels, kernel_size, stride)
        self._project_conv(in_channels, out_channels)

    def _expand_conv(self, in_channels, out_channels, expand_ratio):
        if expand_ratio != 1:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels * expand_ratio),
                nn.ReLU(inplace=True)
            )
        else:
            self.conv = None

    def _depthwise_conv(self, channels, kernel_size, stride):
        self.dwconv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, stride, padding=(kernel_size - 1) // 2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _project_conv(self, in_channels, out_channels):
        if (in_channels != out_channels) or self.out_stage:
            self.project = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.project = None

    def forward(self, x):
        if self.conv is not None:
            x = self.conv(x)
        out = self.dwconv(x)
        if self.project is not None:
            out = self.project(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Edge-friendly latency budget: use block combinations with 1x1 and 3x3-5x5 that fit within 500000 params.
# Example structure with max params:
# Net(
#     in_shape=(3, 32, 32),
#     out_shape=(100,),
#     prm={'lr': 0.01, 'momentum': 0.9},
#     device=torch.device('cpu')
# )