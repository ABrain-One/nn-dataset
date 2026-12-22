import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_factor, norm_layer):
        super().__init__()
        mid_channels = in_channels * expansion_factor
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = norm_layer(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn2 = norm_layer(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.groups = 8
        self.width_mult = 5
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        self.norm_layer = nn.BatchNorm2d
        self.conv1 = nn.Conv2d(self.in_channels, self.groups * 16 // self.width_mult, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = self.norm_layer(self.groups * 16 // self.width_mult)
        self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = nn.Sequential(
            Block(self.groups * 16 // self.width_mult, self.groups * 16 // self.width_mult, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(self.groups * 16 // self.width_mult, self.groups * 64 // self.width_mult, stride=2, expansion_factor=4, norm_layer=self.norm_layer)
        )
        self.layer2 = nn.Sequential(
            Block(self.groups * 64 // self.width_mult, self.groups * 64 // self.width_mult, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(self.groups * 64 // self.width_mult, self.groups * 160 // self.width_mult, stride=2, expansion_factor=4, norm_layer=self.norm_layer),
            Block(self.groups * 160 // self.width_mult, self.groups * 160 // self.width_mult, stride=1, expansion_factor=3, norm_layer=self.norm_layer),
            Block(self.groups * 160 // self.width_mult, self.groups * 320 // self.width_mult, stride=1, expansion_factor=3, norm_layer=self.norm_layer)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.groups * 320 // self.width_mult, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        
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