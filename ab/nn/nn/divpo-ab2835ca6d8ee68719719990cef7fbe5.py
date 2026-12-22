import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, has_residual, has_projection, hidden_channels):
        super().__init__()
        self.has_residual = has_residual
        self.has_projection = has_projection
        
        # Main convolutional path
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Projection mapping for residual path if dimensions change
        if has_projection:
            self.proj = nn.Conv2d(in_channels, out_channels, 1, stride)
        else:
            self.proj = nn.Identity()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.has_residual:
            out += self.proj(identity)
        else:
            out += identity

        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        
        # Residual blocks
        self.layers = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1, has_residual=False, has_projection=True, hidden_channels=64),
            nn.Sequential(
                Block(64, 64, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=64),
                Block(64, 64, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=64)
            ),
            nn.Sequential(
                Block(64, 128, kernel_size=3, stride=2, padding=1, has_residual=True, has_projection=True, hidden_channels=128),
                Block(128, 128, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=128),
                Block(128, 128, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=128)
            ),
            nn.Sequential(
                Block(128, 256, kernel_size=3, stride=2, padding=1, has_residual=True, has_projection=True, hidden_channels=256),
                Block(256, 256, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=256),
                Block(256, 256, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=256),
                Block(256, 256, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=256)
            ),
            nn.Sequential(
                Block(256, 512, kernel_size=3, stride=2, padding=1, has_residual=True, has_projection=True, hidden_channels=512),
                Block(512, 512, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=512),
                Block(512, 512, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, hidden_channels=512)
            )
        )
        
        # Fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.layers(x)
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