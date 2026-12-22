import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_factor=4, groups=1, group_width=None, se_ratio=None):
        super().__init__()
        mid_channels = out_channels // expansion_factor
        self.use_shortcut = in_channels != out_channels or stride != 1
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.se_reduce = None
        self.se_expand = None
        if se_ratio is not None:
            self.se_reduce = nn.AdaptiveAvgPool2d(1)
            self.se_expand = nn.Sequential(
                nn.Linear(out_channels, out_channels * se_ratio, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(out_channels * se_ratio, out_channels, bias=False),
                nn.Sigmoid()
            )
        
        self.shortcut = None
        if self.use_shortcut:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out, inplace=True)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = nn.functional.relu(out, inplace=True)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.se_reduce is not None:
            se = self.se_reduce(out)
            se = self.se_expand(se)
            out *= se
        
        if self.use_shortcut:
            identity = self.shortcut(identity)
        
        out += identity
        out = nn.functional.relu(out, inplace=True)
        
        return out

class EfficientNet(nn.Module):
    def __init__(self, in_channels, num_classes, stem_out_channels, block_configs, groups, group_widths, se_ratios):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, stem_out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(stem_out_channels)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.blocks = nn.ModuleList()
        prev_channels = stem_out_channels
        curr_stride = 2
        for i, (out_channels, num_blocks, stride, expansion_factor, groups_i, group_width_i, se_ratio) in enumerate(block_configs):
            for j in range(num_blocks):
                block = BottleneckBlock(prev_channels, out_channels, stride if j == 0 else 1, 
                                       expansion_factor, groups_i, group_width_i, se_ratio)
                self.blocks.append(block)
                prev_channels = out_channels
                curr_stride *= stride if j == 0 else 1
        
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(prev_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.max_pool(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.prm = prm
        
        # EfficientNet configuration for CIFAR-10
        stem_out_channels = 32
        block_configs = [
            (16, 1, 1, 1, 1, 1, None),
            (24, 2, 2, 6, 1, 1, None),
            (40, 2, 2, 6, 1, 1, None),
            (80, 3, 2, 6, 1, 1, None),
            (112, 3, 1, 6, 1, 1, None),
            (192, 3, 2, 6, 1, 1, None),
            (320, 1, 1, 6, 1, 1, None)
        ]
        groups = 32
        group_widths = [1, 1, 1, 3, 3, 6, 6]
        se_ratios = [None, None, None, None, None, None, None]
        
        self.stem_out_channels = stem_out_channels
        self.block_configs = block_configs
        self.groups = groups
        self.group_widths = group_widths
        self.se_ratios = se_ratios
        
        self.efficientnet = EfficientNet(self.in_channels, self.num_classes, self.stem_out_channels, 
                                         self.block_configs, self.groups, self.group_widths, self.se_ratios)
        self.train_setup(prm)

    def forward(self, x):
        return self.efficientnet(x)

    def train_setup(self, prm):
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