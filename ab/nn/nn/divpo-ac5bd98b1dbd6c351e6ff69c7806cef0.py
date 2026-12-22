import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: str) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        
        # Calculate the number of filters and the size after the stem
        self.first_conv_out_channels = 16
        self.first_conv_kernel_size = 3
        self.first_conv_stride = 1
        self.first_conv_padding = 1
        self.image_size_after_first_conv = self.image_size + 2 * self.first_conv_padding - self.first_conv_kernel_size // 2 * 2
        self.image_size_after_max_pool = self.image_size_after_first_conv // 2
        
        # First convolutional layer with batch normalization and ReLU
        self.stem = nn.Conv2d(self.in_channels, self.first_conv_out_channels, self.first_conv_kernel_size, 
                              self.first_conv_stride, self.first_conv_padding)
        self.bn = nn.BatchNorm2d(self.first_conv_out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Max-pooling layer
        self.max_pool = nn.MaxPool2d(2, 2)
        self.image_size_after_max_pool = self.image_size_after_max_pool // 2
        
        # Depthwise separable convolution followed by batch normalization and ReLU
        self.ds_conv = DepthwiseSeparableConv(self.first_conv_out_channels, 32, 3, 2, 1)
        self.ds_bn = nn.BatchNorm2d(32)
        self.ds_relu = nn.ReLU(inplace=True)
        self.image_size_after_ds_conv = self.image_size_after_max_pool // 2
        
        # Second depthwise separable convolution followed by batch normalization and ReLU
        self.ds_conv2 = DepthwiseSeparableConv(32, 64, 3, 2, 1)
        self.ds_bn2 = nn.BatchNorm2d(64)
        self.ds_relu2 = nn.ReLU(inplace=True)
        self.image_size_after_ds_conv2 = self.image_size_after_ds_conv // 2
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layer
        self.classifier = nn.Linear(64, self.num_classes)
        
        # Initialize weights
        self._initialize_weights()
        
        # Learning rate and momentum from hyperparameters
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.ds_conv(x)
        x = self.ds_bn(x)
        x = self.ds_relu(x)
        x = self.ds_conv2(x)
        x = self.ds_bn2(x)
        x = self.ds_relu2(x)
        x = self.global_avg_pool(x)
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