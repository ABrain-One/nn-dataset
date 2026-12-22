import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, groups=1, width_per_group=8):
        super(Block, self).__init__()
        width = width_per_group * expansion
        self.use_shortcut = stride != 1 or in_channels != out_channels
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.norm3 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out_channels, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        
        if self.use_shortcut:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        
    def forward(self, x):
        identity = x
        
        out = self.norm1(x)
        out = self.act(out)
        out = self.conv1(out)
        
        out = self.norm2(out)
        out = self.act(out)
        out = self.conv2(out)
        
        out = self.norm3(out)
        out = self.act(out)
        out = self.conv3(out)
        
        out += self.shortcut(identity)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.groups = 32
        self.width_per_group = 64 // self.groups
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.norm = nn.BatchNorm2d(64)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = nn.Sequential(
            Block(64, 64, stride=1, expansion=1),
            nn.Sequential(
                *[Block(64, 64, expansion=1) for _ in range(2)]
            )
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=2, expansion=2),
            nn.Sequential(
                *[Block(128, 128, expansion=1) for _ in range(5)]
            )
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=2, expansion=4),
            nn.Sequential(
                *[Block(256, 256, expansion=1) for _ in range(8)]
            )
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=2, expansion=8),
            nn.Sequential(
                *[Block(512, 512, expansion=1) for _ in range(3)]
            )
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.pool(x)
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