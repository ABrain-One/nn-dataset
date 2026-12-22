import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expand = in_channels * expansion
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, self.expand, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.expand),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.expand, self.expand, 3, stride, 1, groups=self.expand, bias=False),
            nn.BatchNorm2d(self.expand),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.expand, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 1, 6),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 2, 6),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 2, 6),
            nn.MaxPool2d(2, 2),
            Block(128, 128, 1, 6)
        )
        self.classifier = nn.Linear(128, num_classes)
        self.to_params = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1)
        return self.classifier(x.view(x.size(0), -1))

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.to_params, momentum=self.momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.functional.cross_entropy(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()