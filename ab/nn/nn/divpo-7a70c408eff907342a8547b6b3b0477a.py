import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            Block(in_shape[1], 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        # Edge-friendly bottleneck for fast inference.
        self.bottleneck = Block(256, 1024, 3, 1, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, out_shape[0])

        self.optimizer = None
        self.criteria = None
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.global_step = 0
        self.device = device

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        for data, labels in train_data:
            data, labels = data.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criteria[0](output, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
            self.global_step += 1

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def forward(self, x):
        x = self.features(x)
        x = self.bottleneck(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}