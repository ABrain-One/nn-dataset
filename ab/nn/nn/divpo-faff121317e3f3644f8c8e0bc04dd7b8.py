import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(32, 64, kernel_size=3, padding=1, bn=True, momentum=prm.get('momentum', 0.9), num_blocks=2),
            nn.MaxPool2d(2),
            self._make_layer(64, 128, kernel_size=3, padding=1, bn=True, momentum=prm.get('momentum', 0.9), num_blocks=2),
            nn.MaxPool2d(2),
            self._make_layer(128, 256, kernel_size=3, padding=1, bn=True, momentum=prm.get('momentum', 0.9), num_blocks=2),
        )
        self.classifier = nn.Linear(256, num_classes)

    def _make_layer(self, channels, new_channels, kernel_size, padding, bn, momentum, num_blocks):
        layers = []
        layers.append(nn.Conv2d(channels, new_channels, kernel_size, padding=padding))
        if bn:
            layers.append(nn.BatchNorm2d(new_channels, momentum=momentum))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, num_blocks):
            layers.append(nn.Conv2d(new_channels, new_channels, kernel_size, padding=padding))
            if bn:
                layers.append(nn.BatchNorm2d(new_channels, momentum=momentum))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem_bn(self.stem(x))
        x = self.feature_extractor(x)
        return self.classifier(x.mean((2, 3)))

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