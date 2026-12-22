import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv_params = in_shape[1:]  # Get the shape parameters (C, H, W)
        in_channels = self.conv_params[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.features = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(32, 64, kernel_size=3, padding=1, pool=True, momentum=prm.get('momentum', 0.9)),
            self._make_layer(64, 128, kernel_size=3, padding=1, pool=True, momentum=prm.get('momentum', 0.9)),
            nn.MaxPool2d(2),
            self._make_layer(128, 256, kernel_size=3, padding=1, pool=True, momentum=prm.get('momentum', 0.9)),
        )
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

    def _make_layer(self, in_channels, out_channels, kernel_size, padding, pool, momentum):
        layer = nn.Sequential(
            nn.BatchNorm2d(in_channels, momentum=momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.MaxPool2d(2) if pool else nn.Identity(),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(inplace=True)
        )
        self.conv_params = [
            out_channels,
            int((self.conv_params[1] // 2) if pool else self.conv_params[1]),
            int((self.conv_params[2] // 2) if pool else self.conv_params[2])
        ]
        return layer

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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