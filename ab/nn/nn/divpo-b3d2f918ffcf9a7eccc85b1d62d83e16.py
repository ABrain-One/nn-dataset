import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_factor, norm_layer):
        super().__init__()
        mid_channels = in_channels * expansion_factor
        
        # Convolutional layer with optional stride
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = norm_layer(mid_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        # Depthwise convolution
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, groups=mid_channels, bias=False)
        self.bn2 = norm_layer(mid_channels)
        self.relu2 = nn.ReLU(inplace=True)
        
        # Pointwise convolution
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = norm_layer(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                norm_layer(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += self.shortcut(identity)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.norm_layer = nn.BatchNorm2d
        
        # First convolutional layer
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn = self.norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stack of residual blocks
        self.layer1 = nn.Sequential(
            Block(64, 64, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(64, 64, stride=1, expansion_factor=1, norm_layer=self.norm_layer)
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=2, expansion_factor=4, norm_layer=self.norm_layer),
            Block(128, 128, stride=1, expansion_factor=1, norm_layer=self.norm_layer)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=2, expansion_factor=4, norm_layer=self.norm_layer),
            Block(256, 256, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(256, 256, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(256, 256, stride=1, expansion_factor=1, norm_layer=self.norm_layer)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=2, expansion_factor=4, norm_layer=self.norm_layer),
            Block(512, 512, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(512, 512, stride=1, expansion_factor=1, norm_layer=self.norm_layer),
            Block(512, 512, stride=1, expansion_factor=1, norm_layer=self.norm_layer)
        )
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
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