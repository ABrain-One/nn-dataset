import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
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
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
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
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 64, 1, 2),
            InvertedResidual(64, 64, 1, 2),
            nn.MaxPool2d(2, 2),
            InvertedResidual(64, 128, 1, 2),
            InvertedResidual(128, 128, 1, 2),
            nn.MaxPool2d(2, 2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 128
        class_count = int(out_shape[0])
        self.classifier = nn.Linear(in_channels * 6 * 6, class_count)
        self.dropout = nn.Dropout(p=0.2)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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

# Auto-generated single-file for InvertedResidual
# Dependencies are down-upwards so all symbols are defined in this module.
# This bit of __pragma__('source')-generated code comes from the bottom of
# the dependency ring and therefore defines the symbol used in forward()
# (e.g., target='x', target='self.conv(x)', target='*torch.nn.Module', ...)
# >>> internal >>>
# 0.07194374920617388
# >>> internal >>>
# {'x', 'self.conv(x)', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.Module', 'torch.nn.