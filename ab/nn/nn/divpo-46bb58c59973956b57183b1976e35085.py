import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, groups=1, width_per_group=64):
        super().__init__()
        width = int(out_channels * (width_per_group / 64)) * expansion
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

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

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.groups = prm.get('groups', 1)
        self.width_per_group = prm.get('width_per_group', 64 // self.groups)
        self.in_channels = in_channels = in_shape[1]
        self.num_classes = num_classes = int(out_shape[0])
        self.depth = [2, 2, 2, 2]
        self.feature_size = 32
        self.stride = 1
        self.stage_feature_size = []
        self.block_list = nn.ModuleList()
        self.block_list.append(
            nn.Conv2d(self.in_channels, self.groups * self.width_per_group, kernel_size=7, stride=2, padding=3))
        self.block_list.append(nn.BatchNorm2d(self.groups * self.width_per_group))
        self.block_list.append(nn.ReLU())
        self.block_list.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        cur_channels = self.groups * self.width_per_group
        for i, block_num in enumerate(self.depth):
            out_channels = self.width_per_group * 2 ** i
            if i == 0:
                stride = 1
            else:
                stride = 2
                self.stride *= 2
            self.block_list.append(
                BottleneckBlock(cur_channels, out_channels, stride=stride, expansion=4,
                                groups=self.groups, width_per_group=self.width_per_group))
            cur_channels = out_channels
            for j in range(block_num - 1):
                self.block_list.append(BottleneckBlock(cur_channels, out_channels, expansion=4,
                                                      groups=self.groups, width_per_group=self.width_per_group))
            self.stage_feature_size.append(int(self.feature_size / self.stride))
        self.feature_size = self.stage_feature_size[-1]
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(cur_channels, num_classes)

    def forward(self, x):
        for layer in self.block_list:
            x = layer(x)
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