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
        
        # Add depthwise convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False))
        layers.append(norm_layer(mid_channels))
        
        # Reduce channels back using 1x1 convolution
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        layers.append(norm_layer(out_channels))
        
        self.layers = nn.Sequential(*layers)
        self.shortcut = nn.Identity()
        
        # Add shortcut if there is a change in spatial dimensions or channels
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
    
    def forward(self, x):
        return self.layers(x) + self.shortcut(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # Extracting input channels from the shape
        num_classes = int(out_shape[0])  # Number of target classes
        stem_channels = 64
        
        # First convolutional layer to match the desired output channels
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3)
        self.norm = nn.BatchNorm2d(stem_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Building residual blocks
        self.blocks = nn.Sequential(
            Block(stem_channels, 64, stride=1, expansion_factor=1),  # Output size: 56x56
            Block(64, 128, stride=2, expansion_factor=4),          # Output size: 28x28
            Block(128, 256, stride=2, expansion_factor=4),         # Output size: 14x14
            Block(256, 512, stride=2, expansion_factor=4)          # Output size: 7x7
        )
        
        # Fully connected layer
        self.classifier = nn.Linear(512, num_classes)
        
        # Setup training parameters
        self.train_setup(prm)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.norm(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.blocks(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)  # Resize to (N, C, 1, 1)
        x = x.view(x.size(0), x.size(1))     # Flatten to (N, C)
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