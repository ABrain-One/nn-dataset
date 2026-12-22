import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic residual block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, hidden_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels * self.expansion)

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
        
        if hasattr(self, 'shortcut'):
            identity = self.shortcut(x)
            
        out += identity
        out = self.relu(out)
        
        return out

# Main Network Class
class Net(nn.Module):
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict[str, float], device: str) -> None:
        super().__init__()
        self.device = device

        # Extracting parameters from in_shape
        in_channels = in_shape[1]
        img_size = in_shape[2]

        # Parameter extraction from hyperparameters dictionary
        self.initial_filters = prm.get('initial_filters', 16)
        self.layer_blocks = prm.get('layer_blocks', [2, 2, 2])
        self.dropout_rate = prm.get('dropout', 0.0)

        # Stem convolutional layer
        self.stem = nn.Conv2d(in_channels, self.initial_filters, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(self.initial_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building residual blocks
        self.layers = []
        features = self.initial_filters
        for layer_idx, num_blocks in enumerate(self.layer_blocks):
            stride = 2 if layer_idx == 0 else 1
            self.layers += [
                ResidualBlock(features, hidden_channels=num_blocks, stride=stride)
            ]
            features = num_blocks * ResidualBlock.expansion

        self.layers = nn.Sequential(*self.layers)

        # Final convolution before classifier
        self.transition_conv = nn.Conv2d(features, prm.get('final_channels', 256), kernel_size=1, bias=False)

        # Adaptive average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(prm.get('final_channels', 256), int(out_shape[0]))
        
        # Dropout layer
        self.dropout = nn.Dropout(self.dropout_rate)

        # Initializing all layers on device
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layers(x)
        
        x = self.transition_conv(x)
        
        x = self.avgpool(x)
        x = x.reshape(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)

        return x

    def train_setup(self, prm: dict[str, float]):
        """Setup for training"""
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_loader: torch.utils.data.DataLoader):
        """Training step"""
        self.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for data in train_loader:
            inputs, labels = data
            inputs, labels = inputs.to(self.device), labels.to(self.device)
                
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc