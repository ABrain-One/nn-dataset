import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Define a simple block with batch normalization and ReLU activation
class SimpleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.build_net()

    def build_net(self):
        in_channels = self.in_shape[1]
        num_classes = self.out_shape[0]
        layers = []

        # First convolutional block
        layers += [SimpleBlock(in_channels, 64)]

        # Add more convolutional blocks
        for _ in range(2):
            layers += [SimpleBlock(64, 64)]

        # Transition block to reduce spatial dimensions and increase channel dimensions
        layers += [
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        ]

        # Add more convolutional blocks
        for _ in range(2):
            layers += [SimpleBlock(128, 128)]

        # Final convolution before classifier
        self.feature_dim = 128
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Conv2d(128, self.feature_dim, kernel_size=1)]
        self.layers = nn.Sequential(*layers)

        # Classifier
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        x = self.layers(x)
        x = self.classifier(x.view(x.size(0), -1))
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