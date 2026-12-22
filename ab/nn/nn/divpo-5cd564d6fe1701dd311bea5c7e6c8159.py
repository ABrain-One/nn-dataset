import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    # NOTE: Block.hyperparameters() => {'groups', 'expand'}
    def __init__(self, dim, stride=1, groups=1, expand=False, **kwargs):
        super().__init__()
        self.stride = stride
        self.groups = groups
        self.expand_ratio = 4 if expand else 1
        self.out_dim = dim * self.expand_ratio
        self.hyperparameters = {'groups': groups, 'expand': expand}
        
        self.conv1 = nn.Conv2d(dim, dim * self.expand_ratio, 1, groups=groups)
        self.bn1 = nn.BatchNorm2d(dim * self.expand_ratio)
        self.act1 = nn.ReLU6(inplace=True)
        
        self.conv2 = nn.Conv2d(dim * self.expand_ratio, dim * self.expand_ratio, 3, stride=stride, padding=1, groups=dim * self.expand_ratio)
        self.bn2 = nn.BatchNorm2d(dim * self.expand_ratio)
        self.act2 = nn.ReLU6(inplace=True)
        
        self.conv3 = nn.Conv2d(dim * self.expand_ratio, dim, 1, groups=groups)
        self.bn3 = nn.BatchNorm2d(dim)
        
        self.dropout = nn.Dropout(0.2, inplace=True)
        
    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            Block(32, expand=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, expand=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        blocks = [
            Block(32, stride=2, expand=True),
            Block(32, groups=32),
            Block(32, groups=32),
            Block(32, stride=2, expand=True),
            Block(32, groups=32),
            Block(32, groups=32),
            Block(32, stride=2, expand=True),
            Block(32, groups=32),
            Block(32, groups=32),
            Block(32, stride=2, expand=True),
            Block(32, groups=32),
            Block(32, groups=32),
        ]
        self.blocks = nn.Sequential(*blocks)
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(32, num_classes)
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                
    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.gap(x)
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