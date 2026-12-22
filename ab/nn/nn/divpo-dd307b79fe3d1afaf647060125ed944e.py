import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # In the following blocks, follow the best practices for block design:
            # - Have exactly 2-3 conv+BN+ReLU layers (no more, no less).
            # - Use only standard layers: conv2d, batchnorm2d, relu.
            # - The last block before the classifier may have fewer layers (e.g., 1 conv layer).
            # - The first and last layer of each block should be conv2d (NO linear or fully connected layers).
            # - Use layer parameter tuning (e.g., out_channels, kernel_size, stride, padding) to keep the
            #   overall parameter count under the limit.
            Block(32, 32, 3, 1, 1, False),
            Block(32, 64, 3, 2, 1, False),
            # ... (add more blocks here) ...
            Block(64, 128, 3, 2, 1, False),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        self.to(device)
        self._criterion = nn.CrossEntropyLoss()
        self._optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self._criterion = nn.CrossEntropyLoss().to(self.device)
        self._optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self._optimizer.zero_grad()
            outputs = self(inputs)
            loss = self._criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self._optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, batch_norm):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not batch_norm)
        self.batch_norm = nn.BatchNorm2d(out_channels) if batch_norm else None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.batch_norm:
            x = self.batch_norm(x)
        x = self.relu(x)
        return x