import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, 3, padding=1, bias=False)
        self.conv1 = nn.Conv2d(in_shape[1], 32, 3, padding=1, bias=False)
        self.conv1 = nn.Conv2d(in_shape[1], 32, 3, padding=1, bias=False)
        self.pth = nn.PReLU(32)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0).to(self.device)
        self.layer1 = self._make_layer(32, 32, 2, 0.03)
        self.layer2 = self._make_layer(32, 64, 2, 0.03)
        self.layer3 = self._make_layer(64, 128, 2, 0.03)
        self.layer4 = self._make_layer(128, 256, 2, 0.03)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  #
        self.fc = nn.Linear(256, out_shape[0]).to(self.device)
        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criterion = nn.CrossEntropyLoss()

    def _make_layer(self, in_channels, out_channels, blocks, m):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1))
        layers.append(nn.PReLU(out_channels))
        layers.append(
            nn.Dropout(
                m
            )
        )
        layers.append(nn.MaxPool2d(kernel_size=2, stride=1, padding=0))
        layers.append(
            nn.BatchNorm2d(out_channels, affine=False)
        )
        for i in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.PReLU(out_channels))
            layers.append(
                nn.Dropout(
                    m
                )
            )
            layers.append(
                nn.BatchNorm2d(out_channels, affine=False)
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.pth(self.conv1(x))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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