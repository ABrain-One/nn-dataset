import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block to define a residual block with batch normalization
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_dropout=False, dropout_rate=0.3):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout_rate = dropout_rate
        
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        
        # Dropout layer
        if self.use_dropout:
            self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        identity = x
        
        # Apply first convolution, batch normalization, ReLU
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # Apply second convolution and batch normalization
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Add shortcut connection
        out += self.shortcut(identity)
        
        # Apply ReLU
        out = self.relu(out)
        
        # Apply dropout if enabled
        if self.use_dropout:
            out = self.dropout(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_dropout = prm.get('dropout', False)
        self.dropout_rate = prm.get('dropout', 0.3)
        
        # Extracting parameters
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        # First convolutional layer
        self.conv_stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn_stem = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(64, 64, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate)
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(128, 128, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate)
        )
        self.layer3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(256, 256, stride=1, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(256, 256, stride=1, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(256, 256, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate)
        )
        self.layer4 = nn.Sequential(
            ResidualBlock(256, 512, stride=2, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(512, 512, stride=1, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate),
            ResidualBlock(512, 512, stride=1, use_dropout=self.use_dropout, dropout_rate=self.dropout_rate)
        )
        
        # Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear_classifier = nn.Linear(512, self.num_classes)

    def forward(self, x):
        # Forward pass through the stem
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Forward pass through the residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling and linear classification
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.linear_classifier(x)
        
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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