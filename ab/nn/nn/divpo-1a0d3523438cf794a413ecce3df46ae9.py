import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        mid_channels = out_channels // expansion
        self.use_residual = in_channels != out_channels or stride != 1
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Identity()
        if self.use_residual:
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

        out += self.shortcut(identity)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self._build_layers(in_shape, out_shape)

    def _build_layers(self, in_shape, out_shape):
        in_channels = in_shape[1]
        num_blocks = [2, 2, 2, 2]
        num_classes = out_shape[0]
        filters = [64, 128, 256, 512]

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.filters = filters
        self.num_blocks = num_blocks

        self.groups = 1
        self.widths = [f * self.groups for f in filters]
        self.strides = [1] + [2] * (len(num_blocks) - 1)

        self.conv_stem = nn.Conv2d(in_channels, self.widths[0], kernel_size=7, stride=self.strides[0], padding=2)
        self.bn_stem = nn.BatchNorm2d(self.widths[0])
        self.act = nn.ReLU()

        stage_1 = [
            Block(
                in_channels=self.widths[i],
                out_channels=self.widths[i+1],
                stride=self.strides[i+1],
                expansion=1,
            ) for i in range(len(filters)-1)
        ]
        self.stage_1 = nn.Sequential(*stage_1)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_head = nn.Linear(self.widths[-1], num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.act(x)

        x = self.stage_1(x)

        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc_head(x)

        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9)
        )
    
    def learn(self, train_loader):
        self.train()
        for data, target in train_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()