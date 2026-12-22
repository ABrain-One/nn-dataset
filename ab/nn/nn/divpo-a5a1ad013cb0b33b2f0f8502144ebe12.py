import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, groups=1, reduction=16):
        super().__init__()
        mid_channels = out_channels // expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // reduction, out_channels, kernel_size=1),
            nn.Sigmoid()
        )
    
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
        
        out = out * self.se(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.groups = 8
        self.reduction = 16
        self.in_channels = in_shape[1]
        self.out_channels = 64
        self.expansion = 4
        self.block_layers = [3, 4, 6, 3]
        self.block_dim = [64, 128, 256, 512]
        self.stride_list = [1, 2, 2, 2]
        self.num_classes = int(out_shape[0])
        
        self.conv1 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=7, stride=self.stride_list[0], padding=3)
        self.bn1 = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        
        self.layer1 = nn.Sequential(*[
            BottleneckBlock(self.out_channels, self.block_dim[0], self.stride_list[1], self.expansion, self.groups, self.reduction)
        ] + [
            BottleneckBlock(self.block_dim[0], self.block_dim[0], 1, self.expansion, self.groups, self.reduction)
            for _ in range(self.block_layers[1] - 1)
        ])
        
        self.layer2 = nn.Sequential(*[
            BottleneckBlock(self.block_dim[0], self.block_dim[1], self.stride_list[2], self.expansion, self.groups, self.reduction)
        ] + [
            BottleneckBlock(self.block_dim[1], self.block_dim[1], 1, self.expansion, self.groups, self.reduction)
            for _ in range(self.block_layers[2] - 1)
        ])
        
        self.layer3 = nn.Sequential(*[
            BottleneckBlock(self.block_dim[1], self.block_dim[2], self.stride_list[3], self.expansion, self.groups, self.reduction)
        ] + [
            BottleneckBlock(self.block_dim[2], self.block_dim[2], 1, self.expansion, self.groups, self.reduction)
            for _ in range(self.block_layers[3] - 1)
        ])
        
        self.layer4 = nn.Sequential(*[
            BottleneckBlock(self.block_dim[2], self.block_dim[3], 1, self.expansion, self.groups, self.reduction)
        ])
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.block_dim[3], self.num_classes)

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
        x = self.classifier(x)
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