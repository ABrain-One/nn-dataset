import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self._build_layers(prm)

    def _build_layers(self, prm):
        layers = []
        
        # First convolutional layer
        layers.append(nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1))
        layers.append(nn.ReLU())
        
        # Depthwise separable convolution
        layers.append(self.DepthwiseSeparableConv(32, 64, stride=2))
        
        # Bottleneck block
        layers.append(self.BottleneckBlock(64, 64, expansion_factor=6, stride=1))
        layers.append(self.BottleneckBlock(64, 64, expansion_factor=6, repeat=2))
        
        # Another depthwise separable convolution
        layers.append(self.DepthwiseSeparableConv(64, 96, stride=2))
        
        # Bottleneck block
        layers.append(self.BottleneckBlock(96, 96, expansion_factor=6, repeat=2))
        
        # Last depthwise separable convolution
        layers.append(self.DepthwiseSeparableConv(96, 128, stride=2))
        
        # Bottleneck block
        layers.append(self.BottleneckBlock(128, 128, expansion_factor=6, repeat=3))
        
        # Final convolution to match classifier input
        layers.append(nn.Conv2d(128, 1280, kernel_size=1, stride=1, padding=0))
        
        # Average pooling
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        
        # Classifier
        layers.append(nn.Flatten())
        layers.append(nn.Linear(1280, self.num_classes))
        
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        return self.features(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()

    class DepthwiseSeparableConv(nn.Module):
        def __init__(self, in_channels, out_channels, stride=1):
            super().__init__()
            self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
            self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.depthwise(x)
            x = self.pointwise(x)
            x = self.bn(x)
            x = self.relu(x)
            return x

    class BottleneckBlock(nn.Module):
        def __init__(self, in_channels, out_channels, expansion_factor, stride=1, repeat=0):
            super().__init__()
            hidden_dim = in_channels * expansion_factor
            layers = [nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)]
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            if in_channels != out_channels or stride != 1:
                layers.insert(0, nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False))
            self.layers = nn.Sequential(*layers)
            self.shortcut = nn.Identity()

        def forward(self, x):
            identity = x
            x = self.layers(x)
            return x + self.shortcut(identity)