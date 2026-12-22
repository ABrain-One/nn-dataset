import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block for residual building
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)

        if stride != 1 or in_channels != out_channels * self.expansion:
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

        if hasattr(self, 'shortcut'):
            identity = self.shortcut(x)

        out += identity
        out = self.relu(out)
        
        return out


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class CifarBranch(nn.Module):
    def __init__(self, in_channels, branch_channels, kernel_size):
        super(CifarBranch, self).__init__()
        self.basic_conv = BasicConv2d(in_channels, branch_channels, kernel_size, padding=1)
        self.residual_block = ResidualBlock(branch_channels, branch_channels)

    def forward(self, x):
        x = self.basic_conv(x)
        x = self.residual_block(x)
        return x


class ShuffleUnit(nn.Module):
    def __init__(self, in_channels, split_ratio=0.5, group_width=8):
        super(ShuffleUnit, self).__init__()
        assert 0 < split_ratio <= 1, 'The ratio of split must be in (0, 1]'
        assert group_width % 2 == 0, 'Group width should be even'

        channels_per_group = int(in_channels * split_ratio // group_width)

        self.grouped_conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, groups=in_channels, bias=False)
        self.grouped_bn1 = nn.BatchNorm2d(in_channels)

        self.shuffled_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, groups=group_width, bias=False)
        self.shuffled_bn = nn.BatchNorm2d(in_channels)

        self.projecting_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.projecting_bn = nn.BatchNorm2d(in_channels)

        self.split_ratio = split_ratio
        self.branch_channels = in_channels

    def shuffle(self, x):
        batch_size, channels, height, width = x.size()
        x = x.view(batch_size, channels, height, width * self.split_ratio, self.branch_channels // self.split_ratio)
        x = x.transpose(3, 4).contiguous()
        x = x.view(batch_size, channels, height * self.split_ratio, width, self.branch_channels // self.split_ratio)
        return x.contiguous()

    def forward(self, x):
        grouped_x = self.grouped_conv1(x)
        grouped_x = self.grouped_bn1(grouped_x)
        grouped_x = self.shuffle(grouped_x)

        shuffled_x = self.shuffled_conv(grouped_x)
        shuffled_x = self.shuffled_bn(shuffled_x)

        projecting_x = self.projecting_conv(shuffled_x)
        projecting_x = self.projecting_bn(projecting_x)

        return projecting_x


class ShuffleNetV2(nn.Module):
    def __init__(self, num_classes=10, in_channels=3, init_channels=24, group_width=8):
        super(ShuffleNetV2, self).__init__()
        self.stage_repeats = [4, 8, 4]
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.init_channels = init_channels
        self.group_width = group_width

        self.frontend_conv = BasicConv2d(in_channels, init_channels, kernel_size=3, padding=1)
        self.feature_extractor = self.make_features()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(init_channels, num_classes)

    def make_features(self):
        layers = []
        for repeat in self.stage_repeats:
            layers.append(ShuffleUnit(self.in_channels, group_width=self.group_width))
            self.in_channels *= 2
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.frontend_conv(x)
        x = self.feature_extractor(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.linear(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, self.num_classes)

        self.apply(self._initialize_weights)

    def _initialize_weights(self, m):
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

    def forward(self, x):
        x = self.features(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, targets in train_data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()


# Example usage:
# net = Net((1, 32, 32), (10,), {'lr': 0.01, 'momentum': 0.9}, device=torch.device("cpu"))
# net.train_setup({'lr': 0.01, 'momentum': 0.9})
# net.learn(train_loader)