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
            # d=1, s=1, n=3, r=16, m=1
            # e.g. InvertedResidual(32, 32, 32, 1, 1)
            # ... (fill with 9 inverted residual blocks) ...
            nn.Dropout(p=prm.get('dropout', 0.3)),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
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
        x = self.avgpool(x)
        x = self.classifier(x)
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

# Edge-friendly inverted residual block (to keep latency low)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_stage):
        super().__init__()
        self.out_stage = out_stage
        self.stride = stride
        self.expand_channels = in_channels * expand_ratio
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            # pointwise
            layers.append(nn.Conv2d(in_channels, self.expand_channels, kernel_size=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(self.expand_channels))
            layers.append(nn.ReLU6(inplace=True))
        # depthwise
        layers.append(nn.Conv2d(self.expand_channels, self.expand_channels, kernel_size=3, stride=stride, padding=1, groups=self.expand_channels, bias=False))
        layers.append(nn.BatchNorm2d(self.expand_channels))
        layers.append(nn.ReLU6(inplace=True))
        if expand_ratio != 1:
            # pointwise
            layers.append(nn.Conv2d(self.expand_channels, out_channels, kernel_size=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)
        if not out_stage:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Example of inverted residual block with specified parameters (this is not the complete block; it's a template)
# InvertedResidual(in_channels, out_channels, stride, expand_ratio, out_stage)