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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels correctly
        num_classes = int(out_shape[0])
        
        # First layer: channels-first (C, H, W) -> 32x32
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU()
        
        # Depthwise separable convolution followed by max-pooling -> 16x16
        self.ds1 = DepthwiseSeparableConv(32, 64, kernel_size=3, stride=1, padding=1)
        self.ds1_bn = nn.BatchNorm2d(64)
        self.ds1_relu = nn.ReLU()
        self.ds1_pool = nn.MaxPool2d(2, stride=2)
        
        # Depthwise separable convolution followed by max-pooling -> 8x8
        self.ds2 = DepthwiseSeparableConv(64, 128, kernel_size=3, stride=1, padding=1)
        self.ds2_bn = nn.BatchNorm2d(128)
        self.ds2_relu = nn.ReLU()
        self.ds2_pool = nn.MaxPool2d(2, stride=2)
        
        # Depthwise separable convolution followed by max-pooling -> 4x4
        self.ds3 = DepthwiseSeparableConv(128, 256, kernel_size=3, stride=1, padding=1)
        self.ds3_bn = nn.BatchNorm2d(256)
        self.ds3_relu = nn.ReLU()
        self.ds3_pool = nn.MaxPool2d(2, stride=2)
        
        # Depthwise separable convolution -> 4x4
        self.ds4 = DepthwiseSeparableConv(256, 512, kernel_size=3, stride=1, padding=1)
        self.ds4_bn = nn.BatchNorm2d(512)
        self.ds4_relu = nn.ReLU()
        
        # Fully connected layer -> num_classes
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        
        x = self.ds1(x)
        x = self.ds1_bn(x)
        x = self.ds1_relu(x)
        x = self.ds1_pool(x)
        
        x = self.ds2(x)
        x = self.ds2_bn(x)
        x = self.ds2_relu(x)
        x = self.ds2_pool(x)
        
        x = self.ds3(x)
        x = self.ds3_bn(x)
        x = self.ds3_relu(x)
        x = self.ds3_pool(x)
        
        x = self.ds4(x)
        x = self.ds4_bn(x)
        x = self.ds4_relu(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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