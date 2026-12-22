import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic Residual Block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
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
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict[str, float], device: str) -> None:
        super().__init__()
        self.device = device
        
        # Extracting parameters
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = 16
        block_depth = 8
        self.dropout_rate = prm.get('dropout', 0.0)
        
        # Building convolutional stem
        self.conv_stem = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn_stem = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Building residual layers
        self.layer1 = self._make_layer(base_width, base_width * 4, blocks=block_depth, stride=1)
        self.layer2 = self._make_layer(base_width * 4, base_width * 8, blocks=block_depth, stride=2)
        self.layer3 = self._make_layer(base_width * 8, base_width * 16, blocks=block_depth, stride=2)
        
        # Building average pooling and fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_width * 16 * ResidualBlock.expansion, num_classes)
        
        # Applying dropout if specified
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)
        else:
            self.dropout = None
            
        # Moving network to the specified device
        self.to(device)
            
    @staticmethod
    def _make_layer(in_channels: int, out_channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """Builds one layer of residual blocks."""
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))

        in_channels = out_channels * ResidualBlock.expansion
        for _ in range(1, blocks):
            layers.append(ResidualBlock(in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        if self.dropout is not None:
            x = self.dropout(x)
            
        x = self.fc(x)
        return x

    def train_setup(self, prm: dict[str, float]) -> None:
        """Sets up training configuration including moving model to device and initializing optimizer and criterion."""
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9)
        )
    
    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        """Trains the model on given data loader."""
        self.train()
        for inputs, targets in train_data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, targets)
            loss.backward()
            self.optimizer.step()

# Example usage:
# net = Net((3, 32, 32), (10,), {'lr': 0.01, 'momentum': 0.9}, 'cpu')
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_loader)