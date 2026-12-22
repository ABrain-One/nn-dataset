import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.features = nn.Sequential(
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 256),
            Block(256, 256, stride=2),
            Block(256, 512),
            Block(512, 512, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = self.criteria.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return super().__repr__() + f'\nParameters: {nn.utils.parameters_to_vector(self.parameters()).numel()}'

def check_shape(shape):
    assert len(shape) == 4, 'Expected (N, C, H, W) or (C, H, W), but got: {shape}'
    assert shape[0] in {1, 3}, 'Expected 1 or 3 channels, but got: {shape[0]}'

def within_shape_bounds(layer_shape, in_shape):
    check_shape(in_shape)
    expected_channels = layer_shape[1]
    if layer_shape[0] == 1:
        assert in_shape[0] == 1, 'Input channels do not match (expected 1, but got {in_shape[0]})'
    elif layer_shape[0] == 3:
        assert in_shape[0] in {1, 3}, 'Input channels do not match (expected 3, but got {in_shape[0]})'
    else:
        assert layer_shape[0] == in_shape[0], 'Input channels do not match (expected {layer_shape[0]}, but got {in_shape[0]})'
    return True