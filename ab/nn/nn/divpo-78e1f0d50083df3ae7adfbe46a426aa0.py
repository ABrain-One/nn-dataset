import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Dilated convolution block for MobileNetV3 """

    def __init__(self, in_channels, out_channels, stride, dilated_rate):
        super(Block, self).__init__()
        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=dilated_rate,
                groups=in_channels,
                dilation=dilated_rate
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            # pw
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0
            ),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.conv(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = self.build_features(in_shape)
        self.classifier = nn.Linear(32, int(out_shape[0]))
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def build_features(self, in_shape):
        in_channels = in_shape[1]
        layers = []
        # Stable 3x3 stem to avoid channel mismatch
        layers.append(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1)
        )
        layers.append(nn.BatchNorm2d(16))
        layers.append(nn.ReLU(inplace=True))

        # Layer combinations to reach 32 channels
        layers.append(
            Block(16, 16, 1, 1)
        )
        layers.append(
            Block(16, 16, 2, 2)
        )
        layers.append(
            Block(16, 32, 1, 4)
        )

        # Final 7x7 to align with CIFAR-10 input size
        layers.append(
            nn.Conv2d(32, 32, kernel_size=7, stride=1, padding=3)
        )
        layers.append(nn.BatchNorm2d(32))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()