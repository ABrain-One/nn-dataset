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
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(32, 64, 8, 3, padding=1),
            nn.MaxPool2d(2),
            self._make_layer(64, 128, 4, 3, padding=1),
            nn.MaxPool2d(2),
            self._make_layer(128, 256, 2, 3, padding=1),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _make_layer(self, in_channels, out_channels, blocks, kernel_size, padding):
        layer = nn.Sequential()
        for _ in range(blocks):
            layer.add_module(f"conv_{in_channels}_{out_channels}", nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding))
            layer.add_module(f"bn_{in_channels}_{out_channels}", nn.BatchNorm2d(out_channels))
            layer.add_module(f"relu_{in_channels}_{out_channels}", nn.ReLU(inplace=True))
            in_channels = out_channels
        return layer

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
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