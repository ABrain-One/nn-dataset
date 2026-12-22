import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depth-wise separable convolution
class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(SeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = num_classes = out_shape[0]
        
        # Calculate the number of filters and the size after the stem convolution
        self.filters = [in_channels, 32, 64, 128, 256]
        self.size = self.image_size
        
        # Stem convolution
        self.stem = nn.Conv2d(in_channels, self.filters[1], kernel_size=3, stride=1, padding=1)
        self.stem_bn = nn.BatchNorm2d(self.filters[1])
        self.stem_act = nn.ReLU(inplace=True)
        self.size //= 1
        
        # First depth-wise separable convolution
        self.sep1 = SeparableConv(self.filters[1], self.filters[2], kernel_size=3, stride=2, padding=1)
        self.sep1_bn = nn.BatchNorm2d(self.filters[2])
        self.sep1_act = nn.ReLU(inplace=True)
        self.size //= 2
        
        # Second depth-wise separable convolution
        self.sep2 = SeparableConv(self.filters[2], self.filters[3], kernel_size=3, stride=2, padding=1)
        self.sep2_bn = nn.BatchNorm2d(self.filters[3])
        self.sep2_act = nn.ReLU(inplace=True)
        self.size //= 2
        
        # Third depth-wise separable convolution
        self.sep3 = SeparableConv(self.filters[3], self.filters[4], kernel_size=3, stride=2, padding=1)
        self.sep3_bn = nn.BatchNorm2d(self.filters[4])
        self.sep3_act = nn.ReLU(inplace=True)
        self.size //= 2
        
        # Pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.filters[4], num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem convolution
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_act(x)
        
        # First depth-wise separable convolution
        x = self.sep1(x)
        x = self.sep1_bn(x)
        x = self.sep1_act(x)
        
        # Second depth-wise separable convolution
        x = self.sep2(x)
        x = self.sep2_bn(x)
        x = self.sep2_act(x)
        
        # Third depth-wise separable convolution
        x = self.sep3(x)
        x = self.sep3_bn(x)
        x = self.sep3_act(x)
        
        # Pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()