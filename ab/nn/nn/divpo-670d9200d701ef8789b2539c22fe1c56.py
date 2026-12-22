import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise Separable Convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(DepthwiseSeparableConv, self).__init__()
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
        
        # Calculate the size of the feature map after the stem convolution
        stem_size = self.image_size // 2
        
        # Stem convolution
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU(inplace=True)
        self.stem_size = stem_size
        
        # Depthwise Separable Convolution + Pooling
        self.ds_conv1 = DepthwiseSeparableConv(32, 64, kernel_size=3, stride=2, padding=1)
        self.ds_conv1_bn = nn.BatchNorm2d(64)
        self.ds_conv1_relu = nn.ReLU(inplace=True)
        self.ds_conv1_pool = nn.MaxPool2d(2, 2)
        self.ds_conv1_size = stem_size // 2
        
        # Depthwise Separable Convolution + Pooling
        self.ds_conv2 = DepthwiseSeparableConv(64, 128, kernel_size=3, stride=2, padding=1)
        self.ds_conv2_bn = nn.BatchNorm2d(128)
        self.ds_conv2_relu = nn.ReLU(inplace=True)
        self.ds_conv2_pool = nn.MaxPool2d(2, 2)
        self.ds_conv2_size = self.ds_conv1_size // 2
        
        # Last convolution before classification
        self.conv = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.conv_bn = nn.BatchNorm2d(256)
        self.conv_relu = nn.ReLU(inplace=True)
        self.conv_size = self.ds_conv2_size // 2
        
        # Classifier
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        
        x = self.ds_conv1(x)
        x = self.ds_conv1_bn(x)
        x = self.ds_conv1_relu(x)
        x = self.ds_conv1_pool(x)
        
        x = self.ds_conv2(x)
        x = self.ds_conv2_bn(x)
        x = self.ds_conv2_relu(x)
        x = self.ds_conv2_pool(x)
        
        x = self.conv(x)
        x = self.conv_bn(x)
        x = self.conv_relu(x)
        
        # Average pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm: dict):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()