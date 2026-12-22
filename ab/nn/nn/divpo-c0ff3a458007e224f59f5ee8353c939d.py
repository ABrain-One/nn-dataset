import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expansion

        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, in_channels * self.expand_ratio, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * self.expand_ratio),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(in_channels * self.expand_ratio, in_channels * self.expand_ratio, kernel_size=3, stride=stride, padding=1, groups=in_channels * self.expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * self.expand_ratio),
            # pw-linear
            nn.Conv2d(in_channels * self.expand_ratio, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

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
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=1),
            Block(32, 32, expansion=4),
            Block(32, 32, expansion=4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.blocks = nn.Sequential(
            Block(32, 32, expansion=1),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=4),
            Block(64, 64, expansion=4),
            Block(64, 64, expansion=4),
            Block(64, 96, stride=2),
            Block(96, 96, expansion=4),
            Block(96, 96, expansion=4),
            Block(96, 96, expansion=4),
            Block(96, 192, stride=2),
            Block(192, 192, expansion=4),
            Block(192, 192, expansion=4),
            Block(192, 192, expansion=4)
        )

        self.conv = nn.Sequential(
            nn.Conv2d(192, 1280, kernel_size=1, stride=1, padding=0, bias=False),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(1280, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.conv(x)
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