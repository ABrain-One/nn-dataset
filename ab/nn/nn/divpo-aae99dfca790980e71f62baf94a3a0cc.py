import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, planes, stride=1, downsample=None, dropout_rate=0.0):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else None
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.dropout:
            out = self.dropout(out)
        
        if self.downsample:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        self.in_channels = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 64, blocks=6, stride=1, dropout_rate=prm.get('dropout', 0.0))
        self.layer2 = self._make_layer(64, 128, blocks=6, stride=2, dropout_rate=prm.get('dropout', 0.0))
        self.layer3 = self._make_layer(128, 256, blocks=6, stride=2, dropout_rate=prm.get('dropout', 0.0))
        self.layer4 = self._make_layer(256, 512, blocks=6, stride=2, dropout_rate=prm.get('dropout', 0.0))
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * Block.expansion, num_classes)
        
        self.initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, blocks, stride, dropout_rate):
        downsample = None
        if stride != 1 or in_channels != out_channels * Block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * Block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * Block.expansion),
            )
        
        layers = [Block(in_channels, out_channels, stride, downsample, dropout_rate)]
        for i in range(1, blocks):
            layers.append(Block(out_channels * Block.expansion, out_channels, dropout_rate=dropout_rate))
        
        return nn.Sequential(*layers)
    
    def initialize_weights(self):
        for m in self.modules():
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
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

# Example usage:
# in_shape = (3, 32, 32)  # CIFAR-10 input shape
# out_shape = (10,)       # CIFAR-10 has 10 classes
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# net = Net(in_shape, out_shape, {'lr': 0.01, 'momentum': 0.9}, device)
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_data)