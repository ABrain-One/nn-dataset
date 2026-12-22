import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Improved Block class with channel_attention and spatial_attention
class ImprovedBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channels = out_channels * expansion
        self.identity = stride != 1 or in_channels != out_channels

        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act1 = nn.ReLU6(inplace=True)

        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.act2 = nn.ReLU6(inplace=True)

        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        # Channel Attention
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, 1, bias=False)
        )

        # Spatial Attention
        self.sa = nn.Sequential(
            nn.Conv2d(out_channels, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        if self.identity:
            identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.act2(x)

        if self.identity:
            identity = self.conv3(x)
            identity = self.bn3(identity)

        x = self.conv3(x)
        x = self.bn3(x)

        # Channel Attention
        x = x * self.ca(x)

        # Spatial Attention
        x = x * self.sa(x)

        if self.identity:
            x = x + identity
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        layers = [
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ImprovedBlock(32, 32, stride=1, expansion=4),
            ImprovedBlock(32, 32, stride=2, expansion=4),
            ImprovedBlock(32, 64, stride=2, expansion=4),
            ImprovedBlock(64, 64, stride=2, expansion=4),
            ImprovedBlock(64, 128, stride=2, expansion=4),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        ]
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))

    def forward(self, x):
        x = self.features(x)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()