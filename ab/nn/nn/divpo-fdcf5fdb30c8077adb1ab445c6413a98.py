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
            # d=1, n=3, r=16, s=1 (for edge-friendly latency)
            # Example block: InvertedResidual(in_channels, 32, 16, s=1)
            # Actual block implementation below in this answer
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # ... more layers ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
        self.to(device)
        self._initialize_weights()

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    # Example inverted residual block for completeness
    class InvertedResidual(nn.Module):
        def __init__(self, in_channels, out_channels, expand_ratio, stride, kernel_size=3):
            super().__init__()
            self.stride = stride
            self.kernel_size = kernel_size
            self.use_res_connect = self.stride == 1 and in_channels == out_channels

            layers = []
            # Expand
            if expand_ratio != 1:
                layers.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, padding=0, bias=False),
                        nn.BatchNorm2d(in_channels * expand_ratio),
                        nn.ReLU6(inplace=True)
                    )
                )
            # Depthwise conv
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio,
                              kernel_size=kernel_size, stride=stride, padding=1,
                              groups=in_channels * expand_ratio, bias=False),
                    nn.BatchNorm2d(in_channels * expand_ratio),
                    nn.ReLU6(inplace=True)
                )
            )
            # Project
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, padding=0, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU6(inplace=True)
                )
            )
            self.conv = nn.Sequential(*layers)

        def forward(self, x):
            if self.use_res_connect:
                return x + self.conv(x)
            else:
                return self.conv(x)