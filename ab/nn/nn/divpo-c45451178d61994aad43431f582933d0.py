import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, groups, width_per_group, dropout_rate):
        super().__init__()
        mid_channels = out_channels // expansion
        self.expansion = expansion
        
        # 1x1 convolution to match channels
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        
        # Grouped convolution
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        # 1x1 convolution to project back to out_channels
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Identity mapping
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = nn.functional.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out = self.dropout(out)
        
        out += self.shortcut(identity)
        out = nn.functional.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.groups = prm.get('groups', 8)
        self.width_per_group = prm.get('width_per_group', 64)
        self.expansion = prm.get('expansion', 4)
        self.dropout_rate = prm.get('dropout_rate', 0.3)
        
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        # First convolution
        self.stem = nn.Conv2d(in_channels, self.width_per_group * self.expansion, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(self.width_per_group * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = nn.Sequential(
            BottleneckBlock(self.width_per_group * self.expansion, self.width_per_group * self.expansion, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate),
            BottleneckBlock(self.width_per_group * self.expansion, self.width_per_group * self.expansion, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate)
        )
        self.layer2 = nn.Sequential(
            BottleneckBlock(self.width_per_group * self.expansion, self.width_per_group * self.expansion * 2, stride=2, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate),
            BottleneckBlock(self.width_per_group * self.expansion * 2, self.width_per_group * self.expansion * 2, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate)
        )
        self.layer3 = nn.Sequential(
            BottleneckBlock(self.width_per_group * self.expansion * 2, self.width_per_group * self.expansion * 4, stride=2, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate),
            BottleneckBlock(self.width_per_group * self.expansion * 4, self.width_per_group * self.expansion * 4, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate),
            BottleneckBlock(self.width_per_group * self.expansion * 4, self.width_per_group * self.expansion * 4, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate),
            BottleneckBlock(self.width_per_group * self.expansion * 4, self.width_per_group * self.expansion * 4, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate)
        )
        self.layer4 = nn.Sequential(
            BottleneckBlock(self.width_per_group * self.expansion * 4, self.width_per_group * self.expansion * 8, stride=2, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate),
            BottleneckBlock(self.width_per_group * self.expansion * 8, self.width_per_group * self.expansion * 8, stride=1, expansion=self.expansion, groups=self.groups, width_per_group=self.width_per_group, dropout_rate=self.dropout_rate)
        )
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.width_per_group * self.expansion * 8, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        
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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()