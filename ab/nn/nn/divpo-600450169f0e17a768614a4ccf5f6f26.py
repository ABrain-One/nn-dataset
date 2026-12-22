import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        mid_channels = in_channels * expansion
        self.use_res_connect = stride != 1 or in_channels != out_channels
        nn.Module.__init__(self)
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if self.use_res_connect:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.use_res_connect:
            identity = self.shortcut(x)
        out += identity
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.groups = 1
        self.width_per_group = 64 // self.groups
        self.mid_channels = self.groups * 64
        self.stem = nn.Conv2d(in_channels, self.width_per_group, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(self.width_per_group)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layers = nn.Sequential(
            Block(64, 64, stride=1, expansion=1),
            nn.Sequential(
                Block(64, 128, stride=2, expansion=4),
                Block(128, 128, stride=1, expansion=4),
                Block(128, 128, stride=1, expansion=4)
            ),
            nn.Sequential(
                Block(128, 256, stride=2, expansion=8),
                Block(256, 256, stride=1, expansion=8),
                Block(256, 256, stride=1, expansion=8),
                Block(256, 256, stride=1, expansion=8)
            ),
            nn.Sequential(
                Block(256, 512, stride=2, expansion=16),
                Block(512, 512, stride=1, expansion=16),
                Block(512, 512, stride=1, expansion=16),
                Block(512, 512, stride=1, expansion=16)
            )
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.layers(x)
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