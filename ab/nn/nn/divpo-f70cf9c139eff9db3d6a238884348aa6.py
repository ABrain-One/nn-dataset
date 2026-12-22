import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        self.ops = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    
    def forward(self, x):
        shortcut = x
        x = self.ops(x)
        if self.use_res_connect:
            x += shortcut
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.norm = nn.BatchNorm2d(32)
        
        self.layers = nn.Sequential(
            Block(32, 16, stride=1, expand_ratio=1),
            nn.Sequential(
                Block(16, 24, stride=2, expand_ratio=4),
                Block(24, 24, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(24, 40, stride=2, expand_ratio=4),
                Block(40, 40, stride=1, expand_ratio=4),
                Block(40, 40, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(40, 80, stride=2, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4)
            ),
            Block(80, 112, stride=1, expand_ratio=6),
            Block(112, 96, stride=1, expand_ratio=6),
            Block(96, 112, stride=1, expand_ratio=6),
            Block(112, 192, stride=2, expand_ratio=6),
            nn.Sequential(
                Block(192, 192, stride=1, expand_ratio=6),
                Block(192, 192, stride=1, expand_ratio=6)
            ),
            Block(192, 320, stride=1, expand_ratio=6)
        )
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.layers(x)
        x = self.pool(x)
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