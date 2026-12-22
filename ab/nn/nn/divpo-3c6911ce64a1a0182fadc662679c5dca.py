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
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(2, 2)
        
        # First residual block
        self.block1 = ResidualBlock(32, 32, stride=1, prm=prm)
        
        # Second residual block
        self.block2 = ResidualBlock(32, 64, stride=2, prm=prm)
        
        # Third residual block
        self.block3 = ResidualBlock(64, 128, stride=2, prm=prm)
        
        # Fourth residual block
        self.block4 = ResidualBlock(128, 256, stride=2, prm=prm)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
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

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, prm):
        super().__init__()
        self.prm = prm
        self.use_projection = in_channels != out_channels or stride != 1
        
        # Projection mapping using 1x1 convolution
        self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride) if self.use_projection else nn.Identity()
        
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.relu = nn.ReLU(inplace=True)
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        # Apply dropout if specified
        self.dropout = nn.Dropout(prm.get('dropout', 0.0)) if 'dropout' in prm else nn.Identity()
    
    def forward(self, x):
        identity = x
        
        # Apply projection if needed
        identity = self.projection(identity)
        
        # First convolution and ReLU
        out = self.conv1(x)
        out = self.relu(out)
        
        # Second convolution
        out = self.conv2(out)
        
        # Apply dropout
        out = self.dropout(out)
        
        # Add identity and apply ReLU
        out += identity
        out = self.relu(out)
        
        return out