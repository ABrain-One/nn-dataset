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
        super(Net, self).__init__()
        self.device = device
        
        # Extracting parameters from in_shape
        assert len(in_shape) == 4, "Input shape should be (batch, channels, height, width)"
        in_channels = in_shape[1]
        
        # Extracting number of classes from out_shape
        num_classes = out_shape[0]
        
        # Initial convolutional layer
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Building the residual network
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        # Fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * ResBlock.expansion, num_classes)

        # Initialization of dropout if specified in hyperparameters
        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

        # Setting up learning rate and momentum
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def _make_layer(self, in_planes: int, planes: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
        strides = [stride] + [1]*(num_blocks-1)
        blocks = []
        for stride in strides:
            blocks.append(ResBlock(in_planes, planes, stride))
            in_planes = planes * ResBlock.expansion
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)

        return out

    def train_setup(self, prm: dict[str, float]) -> None:
        """Sets up the network for training."""
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=self.momentum, weight_decay=prm.get('weight_decay', 0.0))

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        """Trains the network on the provided data."""
        self.train()
        running_loss = 0.0
        for i, data in enumerate(train_data, 0):
            inputs, labels = data
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
        print(f'[Epoch {i+1}] Loss: {running_loss / (i+1):.3f}')

# Ensure proper initialization and usage of the network
if __name__ == "__main__":
    # Example usage
    batch_size = 64
    in_shape = (batch_size, 3, 32, 32)
    out_shape = (10,)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_params = {'lr': 0.01, 'momentum': 0.9}
    
    net = Net(in_shape, out_shape, net_params, device)
    dummy_input = torch.randn(in_shape)
    output = net(dummy_input)
    print(output.shape)  # Should be [batch_size, num_classes]