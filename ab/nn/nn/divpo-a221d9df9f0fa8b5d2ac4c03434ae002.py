import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        mid_channels = out_channels // expansion
        self.expand_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.reduce_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
    def forward(self, x):
        identity = x
        
        out = self.expand_conv(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.reduce_conv(out)
        out = self.bn3(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.classes = out_shape[0]
        self.channels = in_shape[1]
        self.feature_size = in_shape[2]
        self.feature_map_size = self.feature_size // 4
        self._build_layers()

    def _build_layers(self):
        self.conv_stem = nn.Conv2d(self.channels, 64, kernel_size=7, stride=2, padding=3)
        self.feature_blocks = nn.Sequential(
            BottleneckBlock(64, 64, stride=1),
            BottleneckBlock(64, 64),
            BottleneckBlock(64, 128, stride=2),
            BottleneckBlock(128, 128),
            BottleneckBlock(128, 256, stride=2),
            BottleneckBlock(256, 256),
            BottleneckBlock(256, 256),
            BottleneckBlock(256, 512, stride=2),
            BottleneckBlock(512, 512)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_classifier = nn.Linear(512, self.classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.feature_blocks(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc_classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss(),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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