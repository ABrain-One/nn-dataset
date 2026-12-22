import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        hidden_dim = in_channels * expand_ratio
        layers = []
        
        # Pointwise convolution
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        
        # Depthwise convolution
        layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        
        # Pointwise convolution
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.features = nn.Sequential(*layers)
    
    def forward(self, x):
        identity = x
        x = self.features(x)
        if self.use_res_connect:
            x += identity
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        self.num_classes = num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1)
        self.layers = nn.ModuleList([])
        self.layers += [
            Block(16, 32, stride=1, expand_ratio=1),
            Block(32, 32, stride=1, expand_ratio=4),
            Block(32, 64, stride=2, expand_ratio=3),
            Block(64, 64, stride=1, expand_ratio=3),
            Block(64, 96, stride=2, expand_ratio=3),
            Block(96, 96, stride=1, expand_ratio=6),
            Block(96, 128, stride=2, expand_ratio=4),
            Block(128, 128, stride=1, expand_ratio=6)
        ]
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        for layer in self.layers:
            x = layer(x)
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