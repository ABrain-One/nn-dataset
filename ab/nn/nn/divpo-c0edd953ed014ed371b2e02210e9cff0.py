import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=stride, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]  # Extract input channels from in_shape
        self.num_classes = num_classes = out_shape[0]  # Number of target classes
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        # Depthwise separable convolutions with increasing channel size
        self.block1 = DepthwiseSeparableConv(32, 64, stride=2)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.block2 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.block3 = DepthwiseSeparableConv(64, 128, stride=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu = nn.ReLU(inplace=True)
        self.block4 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.block5 = DepthwiseSeparableConv(128, 256, stride=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        self.block6 = DepthwiseSeparableConv(256, 256, stride=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        self.block7 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.block8 = DepthwiseSeparableConv(256, 512, stride=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.relu = nn.ReLU(inplace=True)
        self.block9 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.block10 = DepthwiseSeparableConv(512, 1024, stride=1)
        self.bn7 = nn.BatchNorm2d(1024)
        self.relu = nn.ReLU(inplace=True)
        
        # Fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024, num_classes)
        
        # Initialize weights
        self._initialize_weights()
        
        # Use parameters from hyperparameters dictionary
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.block1(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.block2(x)
        
        x = self.block3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.block4(x)
        
        x = self.block5(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.block6(x)
        x = self.bn5(x)
        x = self.relu(x)
        x = self.block7(x)
        
        x = self.block8(x)
        x = self.bn6(x)
        x = self.relu(x)
        x = self.block9(x)
        
        x = self.block10(x)
        x = self.bn7(x)
        x = self.relu(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.lr,
            momentum=self.momentum,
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