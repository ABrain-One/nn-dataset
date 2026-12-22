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
            # d=3, n=3, r=1/2, k=3, s=1, w=1
            # e.g. InvertedResidual(32, 32, 1, [32, 32, 32])
            InvertedResidual(32, 32, 1, [32, 32, 32]),
            InvertedResidual(32, 64, 2, [32, 48, 64]),
            InvertedResidual(64, 128, 2, [48, 64, 128]),
            # ... more inverted residual blocks ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_size):
        super().__init__()
        self.identity = stride == 1 and in_channels == out_channels

        out_expand = expand_size[0] != in_channels
        in_expand = expand_size[1] != in_channels
        mid_channels = expand_size[2]

        layers = []
        if out_expand != in_expand:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU6(inplace=True)
                )
            )
        if out_expand or stride != 1:
            layers.extend([
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU6(inplace=True)
            ])
        if mid_channels != out_channels:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
            )
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.identity:
            return x + self.block(x)
        else:
            return self.block(x)