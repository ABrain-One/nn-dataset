import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_channels = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        layers = []
        layers.append(nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(hidden_channels))
        layers.append(nn.ReLU6(inplace=True))

        layers.append(nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, groups=hidden_channels, bias=False))
        layers.append(nn.BatchNorm2d(hidden_channels))
        layers.append(nn.ReLU6(inplace=True))

        layers.append(nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expand_ratio=4),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 128, expand_ratio=4)
        )
        self.classifier = nn.Linear(128, num_classes)
        self.dropout_ratio = prm.get('dropout', 0.0)

    def forward(self, x):
        x = self.stem(x)
        B, C, H, W = x.shape
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        if self.training and self.dropout_ratio > 0:
            x = nn.functional.dropout(x, p=self.dropout_ratio, training=True)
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

# Edge-friendly convolutions to make faster, as possible:
# [2, 'max', None, 'max', 'relu', 1..2, 'conv', 0, 'conv', 'relu', 1..2, 'max', None, 'max', 'relu', 2..3, 'conv', 1, 'max', 0, 2..3, 'conv', 2, 'max', 1..2, 'conv', 0, 'max', 1..2, 0..1, 'conv', 'relu', 2..3, 0..1, 'conv']

# Prevent common patterns that make slower:
# ['transpose', 0, 'conv', 2..3, 'transpose', 2..3, 'transpose', 'conv', 2..3, 'transpose', 2..3, 2..3, 'conv']

# Batch: 1..2, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 0..1, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3, 2..3,