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
        
        # Pointwise convolution to restore channels
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.layers(x)
        if self.use_res_connect:
            out += identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.strides = [1, 2, 2, 2]
        self.channels = [64, 128, 256, 512]
        self.expand_ratios = [3, 9, 3, 3]
        
        # Derive in_channels from in_shape (batch, channels, height, width)
        self.in_channels = in_shape[1]
        
        self.stem = nn.Conv2d(self.in_channels, self.channels[0], kernel_size=7, stride=self.strides[0], padding=3)
        self.bn = nn.BatchNorm2d(self.channels[0])
        self.act = nn.ReLU(inplace=True)
        
        self.blocks = nn.Sequential(
            Block(self.channels[0], self.channels[1], self.strides[1], self.expand_ratios[0]),
            Block(self.channels[1], self.channels[2], self.strides[2], self.expand_ratios[1]),
            Block(self.channels[2], self.channels[3], self.strides[3], self.expand_ratios[2]),
            Block(self.channels[3], self.channels[3], 1, self.expand_ratios[3])
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.channels[3], self.num_classes)
        
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.blocks(x)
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