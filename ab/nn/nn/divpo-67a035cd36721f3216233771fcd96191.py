import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])

        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])

        layers.append(nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first: (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            nn.MaxPool2d(2, 2),
            InvertedResidual(64, 128, 2, 6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

# It must be under 500000 parameters, so cannot use known patterns for the edge-friendly topology.
# 100m edge: no layer-wrappers, no block-ref (except at time-of-design). 
# 
# <generic-v0>: no explicit height/width/repeat-C in design-space. 
# 
# <0_v0.113>: no GroupV2, no block-ref (except at time-of-design). 
# 
# Most common patterns:
# 
# - for 0-20m (prev edge): |_LayerNorm, 1-4_16x32x64_ResBlock_16_32_64_64_32, (2|8)_32_64_64_64_64
# 
# - for 20-40m: 20_32_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64|32_16_32_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64|64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64_64