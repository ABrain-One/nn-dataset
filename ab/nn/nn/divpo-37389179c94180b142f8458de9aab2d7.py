import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depth-wise separable convolution
class DepthWiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=stride, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        self.num_classes = num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.gn1 = nn.GroupNorm(32, 32)
        self.act1 = nn.ReLU()
        self.dwse1 = DepthWiseSeparableConv(32, 64, stride=2)
        self.gn2 = nn.GroupNorm(64, 64)
        self.act2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2, padding=1)
        self.dwse2 = DepthWiseSeparableConv(64, 96, stride=1)
        self.gn3 = nn.GroupNorm(96, 96)
        self.act3 = nn.ReLU()
        self.dwse3 = DepthWiseSeparableConv(96, 128, stride=2)
        self.gn4 = nn.GroupNorm(128, 128)
        self.act4 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2, padding=1)
        self.dwse4 = DepthWiseSeparableConv(128, 192, stride=1)
        self.gn5 = nn.GroupNorm(192, 192)
        self.act5 = nn.ReLU()
        self.dwse5 = DepthWiseSeparableConv(192, 320, stride=2)
        self.gn6 = nn.GroupNorm(320, 320)
        self.act6 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.features = nn.Conv2d(320, num_classes, kernel_size=1)
        
    def forward(self, x):
        x = self.stem(x)
        x = self.gn1(x)
        x = self.act1(x)
        x = self.dwse1(x)
        x = self.gn2(x)
        x = self.act2(x)
        x = self.pool1(x)
        x = self.dwse2(x)
        x = self.gn3(x)
        x = self.act3(x)
        x = self.dwse3(x)
        x = self.gn4(x)
        x = self.act4(x)
        x = self.pool2(x)
        x = self.dwse4(x)
        x = self.gn5(x)
        x = self.act5(x)
        x = self.dwse5(x)
        x = self.gn6(x)
        x = self.act6(x)
        x = self.pool3(x)
        x = self.avgpool(x)
        x = self.features(x)
        return x.view(x.size(0), self.num_classes)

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