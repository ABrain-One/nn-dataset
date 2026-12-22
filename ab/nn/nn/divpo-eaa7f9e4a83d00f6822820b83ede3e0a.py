import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Basic Convolutional Block with BatchNorm and ReLU
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# Main Network Architecture
class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: str) -> None:
        super(Net, self).__init__()
        self.device = device
        
        # Extracting input parameters from in_shape and out_shape
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        
        # Building the stem convolutional layer
        self.stem = ConvBlock(self.in_channels, 32)
        
        # Building the main convolutional part of the network
        self.features = nn.Sequential(
            ConvBlock(32, 64, kernel_size=3, stride=2, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBlock(64, 96, kernel_size=3, stride=2, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Global average pooling and fully connected layer
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(96, self.num_classes)
        
        # Moving the model to the specified device
        self.to(self.device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
    
    def train_setup(self, prm: dict):
        # Initializing loss function and optimizer
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), 
                                          lr=prm.get('lr', 0.01), 
                                          momentum=prm.get('momentum', 0.9))
    
    def learn(self, train_data: torch.utils.data.DataLoader):
        self.train()
        running_loss = 0.0
        for inputs, targets in train_data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
        
        return running_loss / len(train_data)

# Example usage:
# net = Net(in_shape=(32, 3, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device='cpu')
# net.train_setup(prm={'lr': 0.01, 'momentum': 0.9})
# train_loader = ...  # Your DataLoader here
# loss = net.learn(train_loader)
# print(f"Training Loss: {loss}")