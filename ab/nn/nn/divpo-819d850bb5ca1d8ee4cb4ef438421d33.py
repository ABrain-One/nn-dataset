import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand=False):
        super().__init__()
        mid_channels = out_channels // 4
        self.expand = expand
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            if expand:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
                )
            else:
                self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
    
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

        out += self.shortcut(identity)
        out = nn.functional.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        stem_channels = 64
        
        self.conv_stem = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3)
        self.bn_stem = nn.BatchNorm2d(stem_channels)
        self.act_stem = nn.ReLU()
        self.pool_stem = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.body = nn.Sequential(
            Block(stem_channels, 64, stride=1, expand=False),
            Block(64, 64, expand=True),
            Block(64, 128, stride=2, expand=False),
            Block(128, 128, expand=True),
            Block(128, 256, stride=2, expand=False),
            Block(256, 256, expand=True),
            Block(256, 512, stride=2, expand=False),
            Block(512, 512, expand=True)
        )
        
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.act_stem(x)
        x = self.pool_stem(x)
        x = self.body(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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