import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv_params = in_shape[1:]  # Get the spatial dimensions and channels from the shape
        in_channels = self.conv_params[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.features = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(32, 64, kernel_size=3, padding=1, maxlength=8, pool=True),
            self._make_layer(64, 128, kernel_size=3, padding=1, maxlength=4, pool=True),
            self._make_layer(128, 256, kernel_size=3, padding=1, maxlength=2, pool=False),
        )
        self.classifier = nn.Linear(256, num_classes)

    def _make_layer(self, in_channels, out_channels, kernel_size, padding, maxlength, pool):
        layers = []
        layers.append(nn.BatchNorm2d(in_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding))
        self.conv_params = [
            out_channels, self.conv_params[1] // 2,
            self.conv_params[2] // 2]
        if self.conv_params[1] <= maxlength:
            pool = False
        if pool:
            layers.append(nn.MaxPool2d(2, stride=2))
            self.conv_params[1] //= 2
            self.conv_params[2] //= 2
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        return self.classifier(x.mean((2, 3)))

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