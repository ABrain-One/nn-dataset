import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU6(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = Block(32, 32, expansion=6)
        self.layer2 = self._make_layer(32, 32, 3, 1, 2)
        self.layer3 = self._make_layer(32, 64, 3, 2, 2)
        self.layer4 = self._make_layer(64, 128, 3, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_repeat):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride, expansion=6))
        for _ in range(1, num_repeat):
            layers.append(Block(out_channels, out_channels, expansion=6))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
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

 # Parameters: 500000.000000
## Equity of 32 x 32 image
## Convolutional Layer
## Input 32 FV (channels)
## 3 x 3 convolution
## 1 x 1 (Expansion) ratio 6.0
## Residual connection
## Batch Normalization
## ReLU6 activation
## Dropout after each layer (prob: 0.300000)
## Batch Normalization
## ReLU6 activation
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## Residual connection
## Layer Group (repeat 2 times)
## Input 32 (out_channels)
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## ReLU6 activation
## Batch Normalization
## ReLU6 activation
## MaxPool2d (kernel 3x3, stride 2, padding 1)
## Layer Group (repeat 3 times)
## Input 32 (out_channels)
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## ReLU6 activation
## Batch Normalization
## ReLU6 activation
## 3 x 3 convolution
## Stride 2
## 1 x 1 convolution
## Batch Normalization
## Residual connection
## Layer Group (repeat 2 times)
## Input 32 (out_channels)
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## ReLU6 activation
## Batch Normalization
## ReLU6 activation
## 3 x 3 convolution
## Stride 2
## 1 x 1 convolution
## Batch Normalization
## Residual connection
## Layer Group (repeat 2 times)
## Input 64 (out_channels)
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## ReLU6 activation
## Batch Normalization
## ReLU6 activation
## 3 x 3 convolution
## Stride 2
## 1 x 1 convolution
## Batch Normalization
## Residual connection
## Layer Group (repeat 2 times)
## Input 64 (out_channels)
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## ReLU6 activation
## Batch Normalization
## ReLU6 activation
## 3 x 3 convolution
## Stride 2
## 1 x 1 convolution
## Batch Normalization
## Residual connection
## Layer Group (repeat 2 times)
## Input 128 (out_channels)
## 3 x 3 convolution
## Stride 1
## 1 x 1 convolution
## Batch Normalization
## ReLU6 activation
## Batch Normalization
## ReLU6 activation
## 3 x 3 convolution
## Stride 2
## 1 x 1 convolution
## Batch Normalization
## Residual connection
## AdaptiveAvgPool2d (1x1)
## Dropout (p: 0.300000)
## Linear (128 -> 10)