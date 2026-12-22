import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)
        self.channels = 32
        self.kernel_size = 3
        self.block_depth = 2
        self.num_blocks = 3
        self.downscale_stages = [2, 4, 6]
        self.pool_kernel_size = 2
        self.num_classes = out_shape[0]
        self.in_channels = in_shape[1]
        self.features = self._make_layers()
        self.classifier = nn.Linear(self.channels, self.num_classes)

    def _block(self, in_channels):
        layers = [
            nn.Conv2d(in_channels, self.channels, kernel_size=self.kernel_size, padding=1, bias=False),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
            *([nn.Conv2d(self.channels, self.channels, kernel_size=self.kernel_size, padding=1, groups=self.channels, bias=False),
               nn.BatchNorm2d(self.channels)] * (self.block_depth - 1)),
        ]
        return nn.Sequential(*layers)

    def _make_layers(self):
        layers = []
        in_channels = self.in_channels
        for i, out_channels in enumerate(self.downscale_stages):
            if i == 0:
                layers.append(
                    nn.Conv2d(in_channels, self.channels, kernel_size=3, stride=2, padding=1, bias=False)
                )
                layers.append(nn.BatchNorm2d(self.channels))
                layers.append(nn.ReLU(inplace=True))
            else:
                block_repeat = self.num_blocks if i < len(self.downscale_stages) - 1 else 1
                layers.append(self._block(in_channels))
                if i != len(self.downscale_stages) - 1:
                    layers.append(nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2))
            in_channels = self.channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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

class supported_hyperparameters:
    def __init__(self):
        self.hyperparameters = {'lr', 'momentum'}

    def __contains__(self, item):
        return item in self.hyperparameters

    def __getitem__(self, item):
        return self.hyperparameters[item]

    def __getattr__(self, item):
        if item in self.hyperparameters:
            return {item}
        else:
            raise AttributeError