import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Bottleneck(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.out_channels = out_shape[0]
        self.block_layers = [2, 2, 2, 2]
        self.block_channels = [64, 128, 256, 512]
        self.strides = [1, 2, 2, 2]

        self.conv1 = nn.Conv2d(self.in_channels, self.block_channels[0], kernel_size=7, stride=self.strides[0], padding=3)
        self.bn1 = nn.BatchNorm2d(self.block_channels[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layers = []
        for i in range(len(self.block_layers)):
            layers = []
            for j in range(self.block_layers[i]):
                if j == 0:
                    layers.append(Bottleneck(self.block_channels[i-1] if i > 0 else self.block_channels[0], 
                                             self.block_channels[i] // 4, 
                                             self.block_channels[i], 
                                             stride=self.strides[i], 
                                             downsample=nn.Sequential(
                                                 nn.Conv2d(self.block_channels[i-1] if i > 0 else self.block_channels[0], 
                                                           self.block_channels[i], 
                                                           kernel_size=1, 
                                                           stride=self.strides[i]), 
                                                 nn.BatchNorm2d(self.block_channels[i]))
                                            ))
                else:
                    layers.append(Bottleneck(self.block_channels[i], 
                                             self.block_channels[i] // 4, 
                                             self.block_channels[i]))
            self.layers += layers
        self.net = nn.Sequential(*self.layers)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.block_channels[-1], self.out_channels)

        self.train_setup(prm)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.net(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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