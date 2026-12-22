import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.block(x)
        out += self.downsample(x)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=1),
            Block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=1),
            Block(512, 512)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self._init_weights(self.features)
        self._init_weights(self.classifier)

    def _init_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.features(x)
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

# Best-effort edge-friendly runtime budget. No multi-GPU, no full layers, no special operations.
# Keep size below 1538697. Aim for overall model size below 500000.
# Allow all standard operations (but no MultiheadAttn, etc).
# Try to make the model as wide (N*64, 64*N, or equivalent) as possible.
# Work exclusively with in_shape = (3, 32, 32) or (32, 32, 3) or (3, 32*32*3)
# Examples of wide blocks:
# self.block = nn.Sequential(
# self.bot1 = nn.Sequential(
# self.bot2 = nn.Sequential(
# self.bot3 = nn.Sequential(
# self.bot4 = nn.Sequential(
# self.bot5 = nn.Sequential(
# self.bot6 = nn.Sequential(
# self.bot7 = nn.Sequential(
# self.bot8 = nn.Sequential(
# self.bot9 = nn.Sequential(
# self.bot10 = nn.Sequential(
# self.bottleneck = nn.Sequential(
# self.bottlenecks = nn.Sequential(
# self.bottlenecks2 = nn.Sequential(
# self.bottlenecks3 = nn.Sequential(
# self.bottlenecks4 = nn.Sequential(
# self.bottlenecks5 = nn.Sequential(
# self.bottlenecks6 = nn.Sequential(
# self.bottlenecks7 = nn.Sequential(
# self.bottlenecks8 = nn.Sequential(
# self.bottlenecks9 = nn.Sequential(
# self.bottlenecks10 = nn.Sequential(
# self.bottlenecks11 = nn.Sequential(
# self.bottlenecks12 = nn.Sequential(
# self.bottlenecks13 = nn.Sequential(
# self.bottlenecks14 = nn.Sequential(
# self.bottlenecks15 = nn.Sequential(
# self.bottlenecks16 = nn.Sequential(
# self.bottlenecks17 = nn.Sequential(
# self.bottlenecks18 = nn.Sequential(
# self.bottlenecks19 = nn.Sequential(
# self.bottlenecks20 = nn.Sequential(
# self.bottlenecks21 = nn.Sequential(
# self.bottlenecks22 = nn.Sequential(
# self.bottlenecks23 = nn.Sequential(
# self.bottlenecks24 = nn.Sequential(
# self.bottlenecks25 = nn.Sequential(
# self.bottlenecks26 = nn.Sequential(
# self.bottlenecks27 = nn.Sequential(
# self.bottlenecks28 = nn.Sequential(
# self.bottlenecks29 = nn.Sequential(
# self.bottlenecks30 = nn.Sequential(
# self.bottlenecks31 = nn.Sequential(
# self.bottlenecks32 = nn.Sequential(
# self.bottlenecks33 = nn.Sequential(
# self.bottlenecks34 = nn.Sequential(
# self.bottlenecks35 = nn.Sequential(
# self.bottlenecks36 = nn.Sequential(
# self.bottlenecks37 = nn.Sequential(
# self.bottlenecks38 = nn.Sequential(
# self.bottlenecks39 = nn.Sequential(
# self.bottlenecks40 = nn.Sequential(
# self.bottlenecks41 = nn.Sequential(
# self.bottlenecks42 = nn.Sequential(
# self.bottlenecks43 = nn.Sequential(
# self.bottlenecks44 = nn.Sequential(
# self.bottlenecks45 = nn.Sequential(
# self.bottlenecks46 = nn.Sequential(
# self.bottlenecks47 = nn.Sequential(
# self.bott