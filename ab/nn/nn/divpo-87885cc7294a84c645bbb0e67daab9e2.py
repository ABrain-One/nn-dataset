import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.use_projection = self.stride != 1 or in_channels != out_channels * expansion

        self.pointwise_conv1 = nn.Conv2d(in_channels, out_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.pointwise_bn1 = nn.BatchNorm2d(out_channels * expansion)
        self.pointwise_relu1 = nn.ReLU6(inplace=True)

        self.depthwise_conv = nn.Conv2d(out_channels * expansion, out_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=out_channels * expansion, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(out_channels * expansion)

        self.pointwise_conv2 = nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.pointwise_bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if self.use_projection:
            x = self.pointwise_conv1(x)
            x = self.pointwise_bn1(x)
            x = self.pointwise_relu1(x)
        else:
            out_channels = x.size(1)
            x = x.mean(dim=(2, 3), keepdim=True)
            x = x.repeat(1, out_channels, 1, 1)

        x = self.depthwise_conv(x)
        x = self.depthwise_bn(x)
        x = self.pointwise_conv2(x)
        x = self.pointwise_bn2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.block1 = nn.Sequential(
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.block2 = nn.Sequential(
            Block(32, 64, 2),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.block3 = nn.Sequential(
            Block(64, 128, 2),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)
        self._initialize_weights()
        self.to_device(prm, device)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def to_device(self, prm, device):
        self.device = device

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)