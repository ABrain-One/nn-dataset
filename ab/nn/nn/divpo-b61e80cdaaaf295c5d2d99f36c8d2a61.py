import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels
        
        hidden_dim = in_channels * expand_ratio
        
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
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
        
        if self.use_residual:
            out += identity
        
        return nn.functional.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_shape[1], 16, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.act = nn.ReLU()
        self.layers = nn.Sequential(
            Block(16, 32, stride=1, expand_ratio=1),
            Block(32, 32, stride=4, expand_ratio=4),
            Block(32, 64, stride=2, expand_ratio=3),
            Block(64, 64, stride=2, expand_ratio=3),
            Block(64, 96, stride=1, expand_ratio=6),
            Block(96, 96, stride=1, expand_ratio=6),
            Block(96, 128, stride=2, expand_ratio=4),
            Block(128, 128, stride=1, expand_ratio=4),
            Block(128, 192, stride=1, expand_ratio=6),
            Block(192, 192, stride=1, expand_ratio=6),
            Block(192, 320, stride=1, expand_ratio=6),
            nn.Conv2d(320, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, self.num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.layers(x)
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