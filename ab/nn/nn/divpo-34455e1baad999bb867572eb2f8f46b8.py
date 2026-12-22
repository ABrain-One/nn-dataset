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
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self._next(x)
        return self._next(x)

    def _next(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # standard: 3 channels, (C, H, W) or (H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self._block_0 = InvertedResidual(32, 32, 1, 2)
        self._block_1 = InvertedResidual(32, 32, 2, 4)
        self._block_2 = InvertedResidual(32, 64, 2, 4)
        self._block_3 = InvertedResidual(64, 64, 1, 4)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = x.transpose(1, 3)
        x = x.narrow(2, 0, 2)
        x = x.transpose(1, 3)
        x = torch.nn.functional.pad(x, (0, 0, 1, 1, 0, 0))
        x = self._block_0(x)
        x = self._block_1(x)
        x = self._block_2(x)
        x = self._block_3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

# Venable hyperpraams (alphabetical sorted)
# (e.g. all from {'dropout', 'lr', 'momentum', 'weight_decay'} except weight_decay in <5)
# 1.0 <= m < 1.4, 2e-1 < lr < 2e-1 (1.1697061747182373 < <tensor: 'module_0.l0.weight'>, <class: _M.0.0._1.27.0._2.0.0._3.0.0.10.0.0._4.0.0._5.0.0._6.0.0._7.0.0.8.0.0._9.0.0._0a.0.0._0b.0.0._0c.0.0._0d.0.0._0e.0.0._0f.0.0._10.0.0._11.0.0._12.0.0._13.0.0._14.0.0._15.0.0._16.0.0._17.0.0._18.0.0._19.0.0._1a.0.0._1b.0.0._1c.0.0._1d.0.0._1e.0.0._1f.0.0._20.0.0._21.0.0._22.0.0._23.0.0._24.0.0._25.0.0._26.0.0._27.0.0._28.0.0._29.0.0._2a.0.0._2b.0.0._2c.0.0._2d.0.0._2e.0.0._2f.0.0._30.0.0._31.0.0._32.0.0._33.0.0._34.0.0._35.0.0._36.0.0._37.0.0._38.0.0._39.0.0._3a.0.0._3b.0.0._3c.0.0._3d.0.0._3e.0.0._3f.0.0.40.0.0.41.0.0.42.0.0.43.0.0.44.0.0.45.0.0.46.0.0.47.0.0.48.0.0.49.0.0.4a.0.0.4b.0.0.4c.0.0.4d.0.0.4e.0.0.4f.0.0.50.0.0.51.0.0.52.0.0.53.0.0.54.0.0.55.0.0.56.0.0.57.0.0.58.0.0.59.0.0.5a.0.0.5b.0.0.5c.0.0.5d.0.0.5e.0.0.5f.0.0.60.0.0.61.0.0.62.0.0.63.0.0.64.0.0.65.0.0.66.0.0.67.0.0.68.0.0.69.0.0.6a.0.0.6b.0.0.6c.0.0.6d.0.0.6e.0.0.6f.0.0.70.0.0.71.0.0.72.0.0.73.0.0.74.0.0.75.