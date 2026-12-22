import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_factor, norm_layer=nn.BatchNorm2d):
        super().__init__()
        mid_channels = in_channels * expansion_factor
        layers = []
        
        # Expand channels using 1x1 convolution
        layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
        layers.append(norm_layer(mid_channels))
        
        # Depthwise convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, groups=mid_channels, bias=False))
        layers.append(norm_layer(mid_channels))
        
        # Squeeze channels back using 1x1 convolution
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(norm_layer(out_channels))
        
        self.layers = nn.Sequential(*layers)
        self.shortcut = nn.Identity()
        
        # Define shortcut if there is a change in spatial dimensions or channels
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        return self.layers(x) + self.shortcut(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = out_shape[0]
        self.in_channels = in_shape[1]
        self.conv_stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(32)
        self.act = nn.ReLU(inplace=True)
        self.feature_blocks = nn.Sequential(
            Block(32, 64, stride=1, expansion_factor=4),
            Block(64, 128, stride=2, expansion_factor=4),
            Block(128, 256, stride=2, expansion_factor=4),
            Block(256, 512, stride=2, expansion_factor=4)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.feature_blocks(x)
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