import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, use_residual=False):
        super().__init__()
        self.use_residual = use_residual
        self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0) if stride != 1 or in_channels != out_channels else nn.Identity()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.use_residual:
            out += self.projection(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        
        self.inc = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.body = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(64, 64, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(64, 128, kernel_size=3, stride=2, padding=1, use_residual=True),
            Block(128, 128, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(128, 128, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(128, 256, kernel_size=3, stride=2, padding=1, use_residual=True),
            Block(256, 256, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(256, 256, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(256, 256, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(256, 512, kernel_size=3, stride=2, padding=1, use_residual=True),
            Block(512, 512, kernel_size=3, stride=1, padding=1, use_residual=True),
            Block(512, 512, kernel_size=3, stride=1, padding=1, use_residual=True)
        )
        self.fc = nn.Linear(512, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.train_setup(prm)

    def forward(self, x):
        x = self.inc(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.body(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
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