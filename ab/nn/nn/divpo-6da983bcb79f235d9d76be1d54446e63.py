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
        
        # Pointwise convolution to increase channels
        layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False))
        layers.append(norm_layer(mid_channels))
        
        # Depthwise separable convolution
        layers.append(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, groups=mid_channels, bias=False))
        layers.append(norm_layer(mid_channels))
        
        # Pointwise convolution to decrease channels
        layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False))
        
        self.layers = nn.Sequential(*layers)
        self.shortcut = nn.Identity()
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
    
    def forward(self, x):
        return self.layers(x) + self.shortcut(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.in_channels = in_shape[1]
        self.input_size = in_shape[2]
        
        # Calculate the number of blocks and their parameters
        self._make_layers()
        
        # First convolutional layer
        self.conv_stem = nn.Conv2d(self.in_channels, self.first_block_in_channels, kernel_size=3, stride=2, padding=1)
        self.norm_stem = nn.BatchNorm2d(self.first_block_in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Feature extraction blocks
        self.blocks = nn.Sequential(*self.blocks)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.last_block_out_channels, self.num_classes)
    
    def _make_layers(self):
        self.blocks = []
        self.first_block_in_channels = 32
        self.last_block_out_channels = 128
        
        # First block with stride 2
        self.blocks.append(Block(
            in_channels=self.first_block_in_channels,
            out_channels=128,
            stride=2,
            expansion_factor=4
        ))
        
        # Middle blocks with stride 1
        for _ in range(5):
            self.blocks.append(Block(
                in_channels=128,
                out_channels=128,
                stride=1,
                expansion_factor=4
            ))
        
        # Last block with stride 2
        self.blocks.append(Block(
            in_channels=128,
            out_channels=self.last_block_out_channels,
            stride=2,
            expansion_factor=4
        ))
    
    def forward(self, x):
        x = self.conv_stem(x)
        x = self.norm_stem(x)
        x = self.relu(x)
        x = self.maxpool(x)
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