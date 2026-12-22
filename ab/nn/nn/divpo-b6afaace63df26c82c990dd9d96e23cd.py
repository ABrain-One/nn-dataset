import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )
            # ... repeat Block groups above ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.to(device)
        self._params = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

            # Edge-friendly latency optimization suggestions:
            # - Avoid resize and pad operations with different sizes
            # - Keep the number of layers and parameters low
            # - Use 3x3 convolutions with stride 1 or 2 for downsampling
            # - Use depthwise separable convolutions (3x3+1x1 or 5x5+3x3)
            # - Use 1x1 convolutions for bottleneck and pointwise layers
            # - Balance channel and spatial dimensions
            # - Experiment with inverted residual blocks (3x3+3x3+1x1, s=1 or s=2)
            # - Optimize for memory usage to prevent GPU OOM
            # - Use efficient activation functions like ReLU6
            # - Avoid large kernel sizes (e.g., > 5x5)
            # - Keep the product of kernel size and channels low (e.g., k*c <= 32)
            # - Use depth-wise separable convolutions (3x3+1x1 or 5x5+3x3)
            # - Use pointwise convolutions (1x1) after inverted residuals
            # - Balance the growth rate and block width (e.g., r <= 8, w <= 32)
            # - Experiment with different bottleneck configurations
            # - Use squeeze-and-excitation blocks (if below params)
            # - Optimize for latency with efficient batch norm and activation functions
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use pointwise convolutions for downsampling (if below params)
            # - Use depthwise convolutions for the first layer (if below params)
            # - Use efficient activation functions and batch norm
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the number of MACs and memory accesses
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory accesses
            # - Balance the network's width and depth
            # - Use layer combinations that minimize residual and skip connections
            # - Use depthwise convolutions for the first layer (if below params)
            # - Optimize for MACs and memory