import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise Separable Convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]  # Derive input channels from in_shape
        self.num_classes = num_classes = out_shape[0]  # Number of target classes
        
        # First convolutional layer with ReLU activation
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.stem_act = nn.ReLU()
        self.stem_norm = nn.BatchNorm2d(32)
        
        # Depthwise Separable Convolution followed by ReLU and BatchNorm
        self.ds_conv1 = DepthwiseSeparableConv(32, 64, kernel_size=3, stride=2, padding=1)
        self.ds_conv1_act = nn.ReLU()
        self.ds_conv1_norm = nn.BatchNorm2d(64)
        
        # Second Depthwise Separable Convolution followed by ReLU and BatchNorm
        self.ds_conv2 = DepthwiseSeparableConv(64, 128, kernel_size=3, stride=2, padding=1)
        self.ds_conv2_act = nn.ReLU()
        self.ds_conv2_norm = nn.BatchNorm2d(128)
        
        # Max-pooling layer
        self.pool = nn.MaxPool2d(2, 2)
        
        # Third Depthwise Separable Convolution followed by ReLU and BatchNorm
        self.ds_conv3 = DepthwiseSeparableConv(128, 256, kernel_size=3, stride=2, padding=1)
        self.ds_conv3_act = nn.ReLU()
        self.ds_conv3_norm = nn.BatchNorm2d(256)
        
        # Fourth Depthwise Separable Convolution
        self.ds_conv4 = DepthwiseSeparableConv(256, 256, kernel_size=3, stride=1, padding=1)
        self.ds_conv4_act = nn.ReLU()
        self.ds_conv4_norm = nn.BatchNorm2d(256)
        
        # Fully connected layer
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        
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
        x = self.stem_act(x)
        x = self.stem_norm(x)
        
        x = self.ds_conv1(x)
        x = self.ds_conv1_act(x)
        x = self.ds_conv1_norm(x)
        
        x = self.ds_conv2(x)
        x = self.ds_conv2_act(x)
        x = self.ds_conv2_norm(x)
        
        x = self.pool(x)
        
        x = self.ds_conv3(x)
        x = self.ds_conv3_act(x)
        x = self.ds_conv3_norm(x)
        
        x = self.ds_conv4(x)
        x = self.ds_conv4_act(x)
        x = self.ds_conv4_norm(x)
        
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.lr,
            momentum=self.momentum,
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()