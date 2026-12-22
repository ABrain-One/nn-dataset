import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # Pointwise convolution (1x1)
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            
            # Depthwise convolution (3x3)
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            
            # Pointwise convolution (1x1)
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        out = self.bottleneck(x)
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        layers = []
        
        # Use a block at least 3 times (e.g. 1x3x1x3, 1x1x1, 1x1x1x1)
        block_sizes = [1, 3, 1]
        block_out_channels = [16, 32, 64]
        
        # Layer 1
        layers += [
            nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(block_out_channels[0]),
            nn.ReLU6(inplace=True)
        ]
        
        # Layer 2
        for i in range(block_sizes[0]):
            layers += [
                Block(block_out_channels[0], block_out_channels[0]),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ]
        
        # Layer 3
        for i in range(block_sizes[1]):
            if i == 0:
                layers += [
                    nn.Conv2d(block_out_channels[0], block_out_channels[1], kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(block_out_channels[1]),
                    nn.ReLU6(inplace=True)
                ]
            else:
                layers += [
                    Block(block_out_channels[1], block_out_channels[1]),
                    nn.MaxPool2d(kernel_size=2, stride=2)
                ]
        
        # Layer 4
        for i in range(block_sizes[2]):
            if i == 0:
                layers += [
                    nn.Conv2d(block_out_channels[1], block_out_channels[2], kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(block_out_channels[2]),
                    nn.ReLU6(inplace=True)
                ]
            else:
                layers += [
                    Block(block_out_channels[2], block_out_channels[2]),
                    nn.MaxPool2d(kernel_size=2, stride=2)
                ]
        
        self.stem = nn.Sequential(*layers)
        self.classifier = nn.Linear(block_out_channels[2], num_classes)
        
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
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