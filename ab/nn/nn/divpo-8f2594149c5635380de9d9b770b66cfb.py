import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Bottleneck residual block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expansion = expansion
        self.out_channels = out_channels
        # First 1x1 convolution to reduce dimensions
        self.conv1 = nn.Conv2d(in_channels, out_channels // expansion, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels // expansion)
        # Convolutional block with optional stride
        self.conv2 = nn.Conv2d(out_channels // expansion, out_channels // expansion, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels // expansion)
        # Second 1x1 convolution to increase dimensions
        self.conv3 = nn.Conv2d(out_channels // expansion, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        # Add identity shortcut if dimensions change
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        # ReLU activation
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        # Apply the first convolution
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        # Apply the second convolution
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        # Apply the third convolution
        out = self.conv3(out)
        out = self.bn3(out)
        # Add shortcut connection
        out += self.shortcut(identity)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First convolutional layer to reduce spatial dimensions
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # Three residual bottleneck blocks
        self.layer1 = nn.Sequential(
            Bottleneck(64, 64, stride=1),
            Bottleneck(64, 64),
            Bottleneck(64, 64)
        )
        self.layer2 = nn.Sequential(
            Bottleneck(64, 128, stride=2),
            Bottleneck(128, 128),
            Bottleneck(128, 128),
            Bottleneck(128, 128)
        )
        self.layer3 = nn.Sequential(
            Bottleneck(128, 256, stride=2),
            Bottleneck(256, 256),
            Bottleneck(256, 256),
            Bottleneck(256, 256),
            Bottleneck(256, 256)
        )
        self.layer4 = nn.Sequential(
            Bottleneck(256, 512, stride=2),
            Bottleneck(512, 512),
            Bottleneck(512, 512)
        )
        # Fully connected layer to classify
        self.classifier = nn.Linear(512, num_classes)
        # Initialize weights
        self._initialize_weights()

    def forward(self, x):
        # Apply the first convolution and transformations
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)
        # Apply all residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # Average pooling and classification
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        # Weight initialization using Kaiming uniform distribution
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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