import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(32)
        self.conv1_relu = nn.ReLU(inplace=True)
        self.in_channel = 32
        self.prm = prm
        self.build_block(out_shape)

    def build_block(self, out_shape):
        num_classes = out_shape[0]
        self.conv2 = nn.Conv2d(self.in_channel, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv2_bn = nn.BatchNorm2d(64)
        self.conv2_relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(64, 64, 1)
        self.layer2 = self.make_layer(64, 128, 2)
        self.layer3 = self.make_layer(128, 256, 2)
        self.classifier = nn.Linear(256, num_classes) 
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def make_layer(self, out_c, channels, stride):
        layers = []
        if stride != 1 or self.in_channel != out_c:
            layers.append(nn.Conv2d(self.in_channel, out_c, kernel_size=1, stride=stride, bias=False))
            layers.append(nn.BatchNorm2d(out_c))
        layers.append(nn.Conv2d(out_c, channels, kernel_size=3, stride=1, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU(inplace=True))
        self.in_channel = channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1_relu(self.conv1_bn(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        feat = torch.flatten(x, 1)
        x = self.classifier(feat)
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