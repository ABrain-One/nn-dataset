import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        
        # Create a stem for the network
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Adjust image size after stem
        self.image_size //= 2
        
        # Create variable to hold the number of channels
        self.channels = 64
        
        # Define the main body of the network
        self.main_body = nn.Sequential()
        for i in range(2):
            self.main_body.add_module(f'block_{i}', Block(self.channels, 64))
        self.channels *= 2
        self.main_body.add_module('conv3_x', nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False))
        self.main_body.add_module('bn3_x', nn.BatchNorm2d(128))
        self.main_body.add_module('relu3_x', nn.ReLU(inplace=True))
        self.image_size //= 2
        for i in range(3):
            self.main_body.add_module(f'block_{i+2}', Block(self.channels, 128))
        self.channels *= 2
        self.main_body.add_module('conv4_x', nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False))
        self.main_body.add_module('bn4_x', nn.BatchNorm2d(256))
        self.main_body.add_module('relu4_x', nn.ReLU(inplace=True))
        self.image_size //= 2
        for i in range(5):
            self.main_body.add_module(f'block_{i+5}', Block(self.channels, 256))
        self.channels *= 2
        self.main_body.add_module('conv5_x', nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False))
        self.main_body.add_module('bn5_x', nn.BatchNorm2d(512))
        self.main_body.add_module('relu5_x', nn.ReLU(inplace=True))
        self.image_size //= 2
        
        # Average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.main_body(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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