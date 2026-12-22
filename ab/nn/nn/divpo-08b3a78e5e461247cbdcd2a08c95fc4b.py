import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            Block(32),
            Block(32),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(0.2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes),
        )

        self.to_target_size = 500000
        self._build_once(self.stem, num_classes)

    def _build_once(self, stem, num_classes):
        in_channels = 32
        num_layers = [2, 2, 3, 3]
        num_channels = [64, 128, 256, 512]
        out_channels = num_channels[0]
        layers = []
        for n, m in zip(num_layers, num_channels):
            layers.append(Block(in_channels))
            layers.append(nn.Conv2d(in_channels, m, kernel_size=3, stride=2, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(m))
            layers.append(nn.ReLU(inplace=True))
            in_channels = m
        layers.append(nn.AdaptiveAvgPool2d((6, 6)))
        layers.append(nn.Dropout(0.2))
        self.stem_train = nn.Sequential(*layers)

        self.stem_train.add_module('head_dropout', nn.Dropout(0.5))
        self.stem_train.add_module('head_linear', nn.Linear(in_channels * 6 * 6, num_classes))
        self.build_classifier(stem, num_classes)
        self.prune_head()

    def build_classifier(self, stem, num_classes):
        self.add_module('head_linear', nn.Linear(4096, num_classes))
        self.add_module('head_dropout', nn.Dropout(0.5))
        self.add_module('head_linear', nn.Linear(4096, num_classes))

    def prune_head(self):
        head_linear = self.head_linear
        head_dropout = self.head_dropout
        self.head_linear = nn.Linear(head_linear.in_features, head_linear.out_features)
        self.head_dropout = nn.Dropout(p=head_dropout.p)

    def forward(self, x):
        x = self.stem(x)
        x = x.view(x.size(0), -1)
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