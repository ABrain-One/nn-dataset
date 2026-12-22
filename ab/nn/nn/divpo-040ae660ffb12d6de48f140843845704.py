import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.global_average_pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels(), self.num_classes)

    def _last_channels(self):
        return self._get_feature_map_channels(-1)

    def _get_feature_map_channels(self, idx):
        return [m.out_channels for m in self.features.modules() if isinstance(m, nn.Conv2d)][idx]

    def build_features(self):
        layers = []
        layers += [
            nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
        ]
        layers += [
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, groups=256, bias=False),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
        ]
        layers += [
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, groups=512, bias=False),
            nn.Conv2d(512, 1024, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(1024, 1024, kernel_size=3, stride=1, padding=1, groups=1024, bias=False),
            nn.Conv2d(1024, 2048, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(2048, 2048, kernel_size=3, stride=1, padding=1, groups=2048, bias=False),
            nn.Conv2d(2048, 4096, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(4096),
            nn.ReLU(inplace=True)
        ]
        layers += [
            nn.Conv2d(4096, 2048, kernel_size=1, stride=1, bias=False),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.global_average_pooling(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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