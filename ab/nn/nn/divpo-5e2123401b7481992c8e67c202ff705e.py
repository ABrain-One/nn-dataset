import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]  # Derive input channels from in_shape
        self.num_classes = int(out_shape[0])  # Number of target classes
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU()
        self.first_block = DepthwiseSeparableConv(32, 64, stride=2)
        self.norm1 = nn.BatchNorm2d(64)
        self.second_block = self._make_block(64, 128, 2, stride=2)
        self.norm2 = nn.BatchNorm2d(128)
        self.third_block = self._make_block(128, 256, 2, stride=2)
        self.norm3 = nn.BatchNorm2d(256)
        self.fourth_block = self._make_block(256, 512, 6, stride=1)
        self.norm4 = nn.BatchNorm2d(512)
        self.fifth_block = self._make_block(512, 1024, 2, stride=2)
        self.norm5 = nn.BatchNorm2d(1024)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, self.num_classes)
        self.train_setup(prm)

    def _make_block(self, in_channels, out_channels, num_blocks, stride):
        blocks = [DepthwiseSeparableConv(in_channels, out_channels, stride=stride)]
        for _ in range(num_blocks - 1):
            blocks.append(DepthwiseSeparableConv(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.first_block(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.second_block(x)
        x = self.norm2(x)
        x = self.relu(x)
        x = self.third_block(x)
        x = self.norm3(x)
        x = self.relu(x)
        x = self.fourth_block(x)
        x = self.norm4(x)
        x = self.relu(x)
        x = self.fifth_block(x)
        x = self.norm5(x)
        x = self.relu(x)
        x = self.pool(x)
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