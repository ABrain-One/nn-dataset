import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Bottleneck residual block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, growth_rate, stride=1):
        super().__init__()
        self.expand = nn.Conv2d(in_channels, growth_rate * 4, kernel_size=1, bias=False)
        self.norm1 = nn.BatchNorm2d(growth_rate * 4)
        self.depthwise = nn.Conv2d(growth_rate * 4, growth_rate * 4, kernel_size=3, stride=stride, padding=1, groups=growth_rate * 4, bias=False)
        self.norm2 = nn.BatchNorm2d(growth_rate * 4)
        self.contract = nn.Conv2d(growth_rate * 4, growth_rate, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != growth_rate:
            self.shortcut = nn.Conv2d(in_channels, growth_rate, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        identity = x

        out = self.expand(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.depthwise(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.contract(out)
        out += self.shortcut(identity)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]  # Derive input channels from in_shape
        self.num_classes = num_classes = int(out_shape[0])  # Number of target classes
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)  # Larger kernel for efficient feature extraction
        self.norm = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Three bottleneck blocks
        self.block1 = Bottleneck(64, 64, stride=1)
        self.block2 = Bottleneck(64, 128, stride=2)
        self.block3 = Bottleneck(128, 256, stride=2)
        self.block4 = Bottleneck(256, 512, stride=2)
        self.pool2 = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.norm(x)
        x = self.relu(x)
        x = self.pool(x)
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        
        x = self.pool2(x)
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