import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic residual block
class ResBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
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
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], 
                 prm: dict[str, float], device: torch.device) -> None:
        super(Net, self).__init__()
        
        self.device = device
        assert len(in_shape) == 4, f"Expected in_shape of length 4, got {len(in_shape)}"
        
        # Extracting parameters
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = prm.get('base_width', 64)
        depth = prm.get('depth', 20)
        dropout_rate = prm.get('dropout', 0.)
        
        # Initial convolutional layer
        self.conv1 = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Building residual blocks
        num_blocks = ((depth - 2) // 6)
        self.layer1 = self._make_layer(base_width,  base_width * 4, num_blocks)
        self.layer2 = self._make_layer(base_width * 4, base_width * 8, num_blocks, stride=2)
        self.layer3 = self._make_layer(base_width * 8, base_width * 16, num_blocks, stride=2)
        
        # Final fully connected layer
        self.fc = nn.Linear(base_width * 16, num_classes)
        
        # Dropout layer
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)
        else:
            self.dropout = lambda x: x
        
        # Initialize parameters
        self._initialize_weights()

    def _make_layer(self, in_planes: int,  planes: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(ResBlock(in_planes, planes, stride))
            in_planes = planes * ResBlock.expansion
        return nn.Sequential(*layers)
    
    def _initialize_weights(self) -> None:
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
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        out = nn.AdaptiveAvgPool2d((1, 1))(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        
        return out
    
    def train_setup(self, prm: dict[str, float]) -> None:
        """Move model to device and initialize criterion & optimizer."""
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), 
                                          momentum=prm.get('momentum', 0.9))

    def learn(self, data_loader: torch.utils.data.DataLoader) -> None:
        """Train the model on provided training data for one epoch."""
        self.train()
        running_loss = 0.0
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
        print(f"Training Loss: {running_loss / len(data_loader)}")
        

# Please instantiate the model via `model = Net((batch, channels, height, width), (classes,), params, device)`