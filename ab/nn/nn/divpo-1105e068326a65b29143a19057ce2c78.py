import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.expand_channels = in_channels * expansion
        self.out_channels = out_channels
        self.use_residual = (in_channels == out_channels) and (stride == 1)

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, self.expand_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.expand_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.expand_channels, self.expand_channels, kernel_size=3, stride=stride, padding=1, groups=self.expand_channels, bias=False),
            nn.BatchNorm2d(self.expand_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.expand_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_residual:
            return x + self.block(x)
        else:
            return self.block(x)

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
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 96, stride=2),
            Block(96, 96),
            Block(96, 96),
            Block(96, 192, stride=2),
            Block(192, 192, expansion=1),
            Block(192, 192),
            Block(192, 192)
        )
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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

                                 
500000 <= 342858.3856500099 <= 500000