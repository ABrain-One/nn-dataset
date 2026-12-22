import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic Residual Block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, hidden_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != hidden_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(hidden_channels * self.expansion)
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
                 prm: dict[str, float], device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        
        # Extracting parameters
        in_channels = in_shape[1]
        base_width = 16
        depth = [2, 2, 2]  # Number of residual blocks per group
        num_classes = out_shape[0]
        learning_rate = prm['lr']
        momentum = prm['momentum']

        # Stem convolutional layer
        self.stem = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building residual groups
        self.layer1 = self._make_layer(base_width, 64, depth[0])
        self.layer2 = self._make_layer(64, 128, depth[1], stride=2)
        self.layer3 = self._make_layer(128, 256, depth[2], stride=2)

        # Fully connected layer
        self.fc = nn.Linear(256 * ResidualBlock.expansion, num_classes)

        # Initialize parameters
        self._initialize_weights()

        # Setup for training
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.criterion = nn.CrossEntropyLoss()
    
    def _make_layer(self, in_channels: int, hidden_channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """Builds one group of residual blocks."""
        layers = []
        layers.append(ResidualBlock(in_channels, hidden_channels, stride))

        in_channels = hidden_channels * ResidualBlock.expansion
        for _ in range(1, blocks):
            layers.append(ResidualBlock(in_channels, hidden_channels))

        return nn.Sequential(*layers)
    
    def _initialize_weights(self) -> None:
        """Initializes weights for convolutional and batch normalization layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        out = self.stem(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        out = nn.AdaptiveAvgPool2d((1, 1))(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)

        return out
    
    def train_setup(self, prm: dict[str, float]) -> None:
        """Sets up the network for training."""
        self.to(self.device)
        self.apply(lambda m: setattr(m, 'training', True))
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)
        self.loss_fn = self.criterion
    
    def learn(self, data_loader: torch.utils.data.DataLoader) -> float:
        """Performs one epoch of training."""
        self.train()
        running_loss = 0.0
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.loss_fn(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
        
        return running_loss / len(data_loader)

# Example usage:
# net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device=torch.device("cpu"))
# net.train_setup(prm={'lr': 0.01, 'momentum': 0.9})
# loss = net.learn(train_data_loader)