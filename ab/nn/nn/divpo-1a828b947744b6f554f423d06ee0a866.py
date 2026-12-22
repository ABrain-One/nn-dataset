import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.norm = nn.BatchNorm2d(32)
        
        # Depthwise separable convolutional blocks
        self.bneck1 = self._build_bottleneck(32, 64, 1, 2, 1, prm)
        self.bneck2 = self._build_bottleneck(64, 128, 2, 2, 1, prm)
        self.bneck3 = self._build_bottleneck(128, 256, 2, 2, 2, prm)
        self.bneck4 = self._build_bottleneck(256, 512, 2, 1, 3, prm)
        
        # Final convolutional layer
        self.conv_final = nn.Conv2d(512, 1280, kernel_size=1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)
    
    def _build_bottleneck(self, in_channels, out_channels, expansion, stride, num_blocks, prm):
        layers = []
        layers.append(
            nn.Sequential(
                DepthwiseSeparableConv(in_channels, in_channels * expansion, kernel_size=3, stride=stride, padding=1),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(in_channels * expansion),
                nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.Dropout(p=prm.get('dropout', 0.0))  # Add dropout if specified
            )
        )
        for _ in range(1, num_blocks):
            layers.append(
                nn.Sequential(
                    DepthwiseSeparableConv(out_channels, out_channels * expansion, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.BatchNorm2d(out_channels * expansion),
                    nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.Dropout(p=prm.get('dropout', 0.0))  # Add dropout if specified
                )
            )
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.norm(x)
        x = self.bneck1(x)
        x = self.bneck2(x)
        x = self.bneck3(x)
        x = self.bneck4(x)
        x = self.conv_final(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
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