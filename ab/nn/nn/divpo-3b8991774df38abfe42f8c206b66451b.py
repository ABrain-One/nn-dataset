import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic Residual Block
class ResBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(planes, planes * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes * self.expansion)

        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )
            
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(x) if hasattr(self, 'shortcut') else x
        out = self.relu(out)
        
        return out

# Main Network Class
class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int], out_shape: tuple[int], prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        
        # Extracting parameters from in_shape
        assert len(in_shape) == 4, "in_shape must be of length 4 (batch, channels, height, width)"
        in_channels = in_shape[1]
        img_size = in_shape[2]

        # Parameters from out_shape
        num_classes = out_shape[0]

        # Initial convolutional layer
        self.stem = nn.Conv2d(in_channels, 16, kernel_size=7, padding=3, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building the residual network
        self.layer1 = self._make_layer(16, 16, 3)
        self.layer2 = self._make_layer(16, 32, 4, stride=2)
        self.layer3 = self._make_layer(32, 64, 6, stride=2)

        # Final averaging pool and linear classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * ResBlock.expansion, num_classes)

        # Dropout layer (optional)
        self.dropout = nn.Dropout(prm.get('dropout', 0.0)) if 'dropout' in prm else nn.Identity()

        # Initialization
        self.init_weights()

    def _make_layer(self, in_planes, planes, num_blocks: int, stride=1) -> nn.Sequential:
        strides = [stride] + [1]*(num_blocks-1)
        blocks = []
        for stride in strides:
            blocks.append(ResBlock(in_planes, planes, stride))
            in_planes = planes * ResBlock.expansion
        return nn.Sequential(*blocks)

    init_range = 0.01
    
    def init_weights(self):
        """Initialize weights for fully connected layer"""
        self.fc.weight.data.uniform_(-self.init_range, self.init_range)
        self.fc.bias.data.fill_(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

    def train_setup(self, prm: dict) -> None:
        """Prepare the network for training."""
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9), 
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_loader: torch.utils.data.DataLoader) -> float:
        """One epoch of training."""
        self.train()
        running_loss = 0.0
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
        
        avg_loss = running_loss / (i+1)
        return avg_loss
    
# Code snippet for easy testing and debugging
if __name__ == "__main__":
    batch_size = 64
    learning_rate = 0.001
    momentum = 0.9
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dummy dataset loader (for illustration purposes)
    from torch.utils.data import DataLoader, random_split
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor

    transform = ToTensor()
    cifar_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_set, val_set = random_split(cifar_dataset, [45000, 5000])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    
    net_params = {'lr': learning_rate, 'momentum': momentum}
    model = Net((batch_size, 3, 32, 32), (10,), net_params, device)
    model.train_setup(net_params)
    
    # Perform one training step
    avg_loss = model.learn(train_loader)
    print(f"Average Loss: {avg_loss}")