import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        self.groups = 8
        self.compression = 1.0
        self._avg_pooling = nn.AdaptiveAvgPool2d(1)
        self.features = nn.Sequential()
        self.in_channels = in_channels
        stem_channels = 16
        self.features.add_module("conv", 
                                nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=1, padding=1))
        self.features.add_module("block1", 
                                Block(stem_channels, 16, stride=1))
        self.features.add_module("block2", 
                                nn.Sequential(
                                    Block(16, 32, stride=2),
                                    Block(32, 32)
                                ))
        self.features.add_module("block3", 
                                nn.Sequential(
                                    Block(32, 64, stride=2),
                                    Block(64, 64),
                                    Block(64, 64)
                                ))
        self.features.add_module("block4", 
                                nn.Sequential(
                                    Block(64, 128, stride=2),
                                    Block(128, 128),
                                    Block(128, 128),
                                    Block(128, 128)
                                ))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self._avg_pooling(x)
        return self.classifier(torch.flatten(x, 1))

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