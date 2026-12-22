import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic residual block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, intermediate_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, intermediate_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(intermediate_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(intermediate_channels, intermediate_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(intermediate_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != intermediate_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, intermediate_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(intermediate_channels * self.expansion)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

# Main Network Class
class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int], out_shape: tuple[int], 
                 prm: dict[str, object], device: torch.device) -> None:
        super().__init__()
        self.device = device

        # Extracting parameters from in_shape and out_shape
        in_channels: int = in_shape[1]
        base_width: int = 16
        self.num_blocks = [2, 2, 2]  # Number of residual blocks per stage
        self.num_classes: int = out_shape[0]

        # Building the convolutional stem
        self.conv_stem = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building the residual network stages
        self.layers: list[nn.Module] = []
        current_width = base_width
        for i, num_block in enumerate(self.num_blocks):
            stride = 2 if i == 0 else 1
            layer = self._make_layer(current_width, base_width * 4, num_block, stride)
            self.layers.append(layer)
            current_width = base_width * 4

        self.layers = nn.Sequential(*self.layers)

        # Building the fully connected layer
        self.fc = nn.Linear(current_width, self.num_classes)

        # Initialization of the learning rate and momentum from hyperparameters
        self.lr: float = prm.get('lr', 0.01)
        self.momentum: float = prm.get('momentum', 0.9)

        # Moving the network to the specified device
        self.to(device)

    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1) -> nn.Module:
        strides = [stride] + [1]*(blocks-1)
        layers = []
        for stride in strides:
            layers.append(ResidualBlock(in_channels, out_channels, stride))
            in_channels = out_channels * ResidualBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.conv_stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layers(x)
        
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x

    def train_setup(self, prm: dict[str, object]):
        """Sets up the training configuration including loss criterion and optimizer."""
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=self.momentum)

    def learn(self, train_data: torch.utils.data.DataLoader):
        """Performs one epoch of training on the given training data."""
        self.train()
        running_loss = 0.0
        for images, labels in train_data:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Train Loss: {running_loss / len(train_data)}")

# Example usage:
# net = Net((batch_size, 3, 32, 32), (num_classes,), {'lr': 0.01, 'momentum': 0.9}, torch.device("cpu"))
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(data_loader)