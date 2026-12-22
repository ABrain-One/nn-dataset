import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        mid_channels = out_channels // expansion
        self.use_residual = in_channels != out_channels or stride != 1
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Identity()
        if self.use_residual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.num_epochs = 1  # Focus on first-epoch performance
        self.batch_size = 128  # Adjust based on resource constraints
        self.channels = in_shape[1]
        self.height = in_shape[2]
        self.width = in_shape[3]
        self.classes = out_shape[0]

        self._features()
        self._classifier()

    def _features(self):
        """Constructs the features of the network"""
        filters = [16, 32, 64]
        strides = [1, 2, 2]
        expansions = [1, 2, 4]
        
        self.stem = nn.Conv2d(self.channels, filters[0], kernel_size=7, stride=strides[0], padding=3)
        self.bn = nn.BatchNorm2d(filters[0])
        self.relu = nn.ReLU(inplace=True)
        
        self.body = nn.Sequential(
            Block(filters[0], filters[1], stride=strides[1], expansion=expansions[0]),
            Block(filters[1], filters[1], expansion=expansions[1]),
            Block(filters[1], filters[2], stride=strides[2], expansion=expansions[2]),
            Block(filters[2], filters[2], expansion=expansions[2])
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _classifier(self):
        self.fc = nn.Linear(64, self.classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        
        x = self.body(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def learn(self, train_data):
        self.train()
        for epoch in range(self.num_epochs):
            running_loss = 0.0
            for batch_idx, (data, target) in enumerate(train_data):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                if batch_idx % 100 == 99:  # print every 100 mini-batches
                    print(f'[Epoch {epoch + 1}, Batch {batch_idx + 1}] loss: {running_loss / 100:.3f}')
                    running_loss = 0.0