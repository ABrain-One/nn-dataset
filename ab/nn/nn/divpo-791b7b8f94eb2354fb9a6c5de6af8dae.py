import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 3, kernel_size=3, padding=1)  # Increase in channels from 1 to 3
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)  # Original convolution layer
        self.bn = nn.BatchNorm2d(32)  # Batch normalization layer
        self.act = nn.ReLU(inplace=True)  # ReLU activation function
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=3, groups=32, bias=False)  # Depthwise convolution
        self.conv3 = nn.Conv2d(64, 128, kernel_size=1, bias=False)  # Pointwise convolution
        self.bn2 = nn.BatchNorm2d(128)  # Batch normalization layer
        self.act2 = nn.ReLU(inplace=True)  # ReLU activation function
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        self.conv4 = nn.Conv2d(128, 128, kernel_size=1, bias=False)  # Pointwise convolution for classification
        self.act3 = nn.Sigmoid()  # Sigmoid activation for attention
        self.classifier = nn.Linear(128, out_shape[0])  # Classifier for final classification

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)  # Increase in channels
        x = self.conv(x)  # Original convolution
        x = self.bn(x)  # Batch normalization
        x = self.act(x)  # Activation
        x = self.conv2(x)  # Depthwise convolution
        x = self.conv3(x)  # Pointwise convolution
        x = self.bn2(x)  # Batch normalization
        x = self.act2(x)  # Activation
        x = self.avgpool(x)  # Global average pooling
        x = self.conv4(x).view(x.size(0), -1)  # Flatten for classification
        x = self.act3(x)  # Sigmoid for attention
        return self.classifier(x)  # Final classification

    def train_setup(self, prm: dict) -> None:
        """Move to device and create optimizer/criterion"""
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: object) -> None:
        """Train the network on the provided training data"""
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()