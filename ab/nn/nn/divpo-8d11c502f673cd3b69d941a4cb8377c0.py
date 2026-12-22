import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.stem_relu = nn.ReLU(inplace=True)
        self.stem_pool = nn.MaxPool2d(3, stride=2, padding=1)
        
        # Residual blocks
        self.blocks = nn.Sequential(
            Block(64, 64, stride=1, expansion=1, prm=prm),
            Block(64, 128, stride=2, expansion=4, prm=prm),
            Block(128, 256, stride=2, expansion=4, prm=prm),
            Block(256, 512, stride=2, expansion=4, prm=prm)
        )
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.stem_pool(x)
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
            momentum=prm.get('momentum', 0.9)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, prm):
        super().__init__()
        mid_channels = in_channels * expansion
        
        # Expand projection
        self.expand = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn_expand = nn.BatchNorm2d(mid_channels)
        
        # Depthwise convolution
        self.depthwise = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False)
        self.bn_depthwise = nn.BatchNorm2d(mid_channels)
        
        # Contract projection
        self.contract = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn_contract = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Skip connection
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False) if in_channels != out_channels or stride != 1 else nn.Identity()

    def forward(self, x):
        identity = x
        
        x = self.expand(x)
        x = self.bn_expand(x)
        x = self.relu(x)
        
        x = self.depthwise(x)
        x = self.bn_depthwise(x)
        x = self.relu(x)
        
        x = self.contract(x)
        x = self.bn_contract(x)
        
        x += self.shortcut(identity)
        x = self.relu(x)
        
        return x