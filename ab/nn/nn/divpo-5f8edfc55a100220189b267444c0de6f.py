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
        # First layer takes in_channels from in_shape[1] when in_shape has 4 dimensions
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.body = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(32, 64, kernel_size=3, padding=1, num_blocks=2),
            nn.MaxPool2d(2),
            self._make_layer(64, 128, kernel_size=3, padding=1, num_blocks=2),
            nn.MaxPool2d(2),
            self._make_layer(128, 256, kernel_size=3, padding=1, num_blocks	=2),
        )
        self.classifier = nn.Linear(256, num_classes)

    def _make_layer(self, in_channels, out_channels, kernel_size, padding, num_blocks):
        layer = nn.Sequential()
        for _ in range(num_blocks):
            layer.add_module(f"conv_{in_channels}_{out_channels}", nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding))
            layer.add_module(f"bn_{in_channels}_{out_channels}", nn.BatchNorm2d(out_channels))
            layer.add_module(f"relu_{in_channels}_{out_channels}", nn.ReLU(inplace=True))
            in_channels = out_channels
        return layer

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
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