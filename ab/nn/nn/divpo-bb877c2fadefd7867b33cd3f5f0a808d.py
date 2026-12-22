import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]  # RGB images have 3 channels
        self.num_classes = num_classes = out_shape[0]
        
        # First convolutional layer with ReLU activation
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(2, 2)
        
        # Depthwise separable convolution followed by another max-pool
        self.ds_conv1 = DepthwiseSeparableConv(32, 64, kernel_size=3, stride=1, padding=1)
        self.ds_relu1 = nn.ReLU()
        self.ds_bn1 = nn.BatchNorm2d(64)
        self.ds_maxpool1 = nn.MaxPool2d(2, 2)
        
        # Depthwise separable convolution followed by another max-pool
        self.ds_conv2 = DepthwiseSeparableConv(64, 128, kernel_size=3, stride=1, padding=1)
        self.ds_relu2 = nn.ReLU()
        self.ds_bn2 = nn.BatchNorm2d(128)
        self.ds_maxpool2 = nn.MaxPool2d(2, 2)
        
        # Depthwise separable convolution followed by another max-pool
        self.ds_conv3 = DepthwiseSeparableConv(128, 256, kernel_size=3, stride=1, padding=1)
        self.ds_relu3 = nn.ReLU()
        self.ds_bn3 = nn.BatchNorm2d(256)
        self.ds_maxpool3 = nn.MaxPool2d(2, 2)
        
        # Fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.maxpool(x)
        
        x = self.ds_conv1(x)
        x = self.ds_relu1(x)
        x = self.ds_bn1(x)
        x = self.ds_maxpool1(x)
        
        x = self.ds_conv2(x)
        x = self.ds_relu2(x)
        x = self.ds_bn2(x)
        x = self.ds_maxpool2(x)
        
        x = self.ds_conv3(x)
        x = self.ds_relu3(x)
        x = self.ds_bn3(x)
        x = self.ds_maxpool3(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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