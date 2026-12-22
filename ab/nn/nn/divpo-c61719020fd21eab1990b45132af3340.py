import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic residual block
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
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

# Main network class: Residual Network
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        layers = []
        for i, nb in enumerate(num_blocks):
            stride = 2 if i == 0 else 1
            layers.append(block(self.in_channels, 64 * block.expansion, stride))
            for j in range(1, nb):
                layers.append(block(64 * block.expansion, 64 * block.expansion, stride=1))
            self.in_channels = 64 * block.expansion * block.expansion
        self.layer1 = nn.Sequential(*layers)
        
        layers = []
        for i, nb in enumerate(num_blocks):
            stride = 2 if i == 0 else 1
            layers.append(block(self.in_channels, 128 * block.expansion, stride))
            for j in range(1, nb):
                layers.append(block(128 * block.expansion, 128 * block.expansion, stride=1))
            self.in_channels = 128 * block.expansion * block.expansion
        self.layer2 = nn.Sequential(*layers)
        
        layers = []
        for i, nb in enumerate(num_blocks):
            stride = 2 if i == 0 else 1
            layers.append(block(self.in_channels, 256 * block.expansion, stride))
            for j in range(1, nb):
                layers.append(block(256 * block.expansion, 256 * block.expansion, stride=1))
            self.in_channels = 256 * block.expansion * block.expansion
        self.layer3 = nn.Sequential(*layers)
        
        layers = []
        for i, nb in enumerate(num_blocks):
            stride = 2 if i == 0 else 1
            layers.append(block(self.in_channels, 512 * block.expansion, stride))
            for j in range(1, nb):
                layers.append(block(512 * block.expansion, 512 * block.expansion, stride=1))
            self.in_channels = 512 * block.expansion * block.expansion
        self.layer4 = nn.Sequential(*layers)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion * block.expansion, num_classes)
        
        self.apply(self._initialize_weights)
    
    def _initialize_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class Net(ResNet):
    def __init__(self, in_shape, out_shape, prm, device):
        num_blocks = [2, 2, 2, 2]  # Example configuration for ResNet-18
        num_classes = int(out_shape[0])
        super(Net, self).__init__(ResidualBlock, num_blocks, num_classes)
        self.device = device
        self.train_setup(prm)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

# Function to create the model
def create_model(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)