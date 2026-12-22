import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Bottleneck residual block
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1):
        super().__init__()
        self.expand_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.expand_bn = nn.BatchNorm2d(mid_channels)
        self.expand_relu = nn.ReLU(inplace=True)
        
        self.square_conv = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.square_bn = nn.BatchNorm2d(mid_channels)
        self.square_relu = nn.ReLU(inplace=True)
        
        self.shrink_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.shrink_bn = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
    def forward(self, x):
        identity = x
        
        x = self.expand_conv(x)
        x = self.expand_bn(x)
        x = self.expand_relu(x)
        
        x = self.square_conv(x)
        x = self.square_bn(x)
        x = self.square_relu(x)
        
        x = self.shrink_conv(x)
        x = self.shrink_bn(x)
        
        x += self.shortcut(identity)
        x = nn.ReLU(inplace=True)(x)
        
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        # Extracting input dimensions
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])

        # First convolutional layer
        self.initial_block = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.initial_bn = nn.BatchNorm2d(64)
        self.initial_relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building residual blocks
        self.bottlenecks = nn.Sequential(
            BottleneckBlock(64, 64, 256, stride=1),
            nn.Sequential(
                BottleneckBlock(256, 64, 256),
                BottleneckBlock(256, 64, 256)
            ),
            nn.Sequential(
                BottleneckBlock(256, 128, 512, stride=2),
                BottleneckBlock(512, 128, 512),
                BottleneckBlock(512, 128, 512)
            ),
            nn.Sequential(
                BottleneckBlock(512, 256, 1024, stride=2),
                BottleneckBlock(1024, 256, 1024),
                BottleneckBlock(1024, 256, 1024),
                BottleneckBlock(1024, 256, 1024)
            ),
            nn.Sequential(
                BottleneckBlock(1024, 512, 2048, stride=2),
                BottleneckBlock(2048, 512, 2048),
                BottleneckBlock(2048, 512, 2048)
            )
        )

        # Final layers
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.initial_block(x)
        x = self.initial_bn(x)
        x = self.initial_relu(x)
        x = self.pool(x)
        x = self.bottlenecks(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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