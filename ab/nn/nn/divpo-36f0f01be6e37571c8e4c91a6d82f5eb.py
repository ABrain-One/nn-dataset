import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, groups, width_per_group, norm_layer):
        super().__init__()
        width = int(out_channels * (width_per_group / 64)) * groups
        # Main path
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = norm_layer(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = norm_layer(width)
        self.conv3 = nn.Conv2d(width, out_channels, kernel_size=1, bias=False)
        self.bn3 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # Shortcut
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                norm_layer(out_channels)
            )
        # Adding dropout before the shortcut connection
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += self.shortcut(identity)
        out = self.relu(out)
        out = self.dropout(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.groups = 32
        self.width_per_group = 64 // self.groups
        self.norm_layer = nn.BatchNorm2d
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = self.norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Define the layers
        self.layer1 = nn.Sequential(
            BottleneckBlock(64, 256, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(256, 256, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer)
        )
        
        self.layer2 = nn.Sequential(
            BottleneckBlock(256, 512, stride=2, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(512, 512, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(512, 512, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer)
        )
        
        self.layer3 = nn.Sequential(
            BottleneckBlock(512, 1024, stride=2, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(1024, 1024, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(1024, 1024, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(1024, 1024, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(1024, 1024, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer)
        )
        
        self.layer4 = nn.Sequential(
            BottleneckBlock(1024, 2048, stride=2, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer),
            BottleneckBlock(2048, 2048, stride=1, expansion=4, groups=self.groups, width_per_group=self.width_per_group, norm_layer=self.norm_layer)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(2048, self.num_classes)
        
        # Initialize parameters
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # Apply specific initialization to the first convolutional layer
        nn.init.kaiming_normal_(self.stem.weight, mode='fan_out', nonlinearity='relu')
        # Apply specific initialization to the last linear layer
        nn.init.normal_(self.classifier.weight, 0, 0.01)
        nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()