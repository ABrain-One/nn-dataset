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

        self.shortcut = nn.Sequential()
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
        
        out += self.shortcut(x)
        out = self.relu(out)
        
        return out

# Main Network Class
class Net(nn.Module):
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict[str, float], device: torch.device) -> None:
        super().__init__()
        self.device = device
        
        # Extracting parameters from input shape
        assert len(in_shape) == 4, "Input shape should be (batch, channels, height, width)"
        in_channels = in_shape[1]
        img_size = in_shape[-1]
        
        # Parameters from hyperparameters
        initial_filters = 16
        baseline_block_count = 20
        compression_ratio = 0.75
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, initial_filters, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(initial_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Building residual structure
        self.layer1 = self._make_layer(initial_filters, 16, baseline_block_count)
        self.layer2 = self._make_layer(16 * ResBlock.expansion, 32, int(baseline_block_count * compression_ratio), stride=2)
        self.layer3 = self._make_layer(32 * ResBlock.expansion, 64, int(baseline_block_count * (compression_ratio ** 2)), stride=2)
        
        # Final averaging pool and fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * ResBlock.expansion, int(out_shape[0]))
        
        # Dropout layer (optional)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))

        # Initialization
        self.initializer = nn.init.kaiming_normal_

        # Attribute storage
        self.in_planes = initial_filters
        self.prms = prm
        self.img_size = img_size
        
        # Device placement
        self.to(device)
        
        # Setup training components
        self.train_setup(prm)
        
    def _make_layer(self, in_planes: int, planes: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
        strides = [stride] + [1]*(num_blocks-1)
        blocks = []
        for stride in strides:
            blocks.append(ResBlock(in_planes, planes, stride))
            in_planes = planes * ResBlock.expansion
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass through network"""
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.dropout(x)
        return x
    
    def train_setup(self, prm: dict[str, float]):
        """Initializes criterion and optimizers."""
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    
    def learn(self, data_loader: torch.utils.data.DataLoader):
        """Learning function used during training"""
        self.train()
        running_loss = 0.0
        for i, data in enumerate(data_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
        epoch_loss = running_loss / len(data_loader)
        return epoch_loss
    
# Ensuring proper execution of the script
if __name__ == "__main__":
    net = Net((1, 3, 32, 32), (1, 10), {"lr": 0.01, "momentum": 0.9}, torch.device("cpu"))
    print(net)