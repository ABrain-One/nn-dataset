import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # In the following blocks, follow the pattern of:
            #   1x1 Conv, DW Conv, 3x3 Conv, DW Conv, Skip Connection
            # Use DW Conv (Depthwise Separable Conv) for efficient channel reduction.
            # Example block:
            # nn.Sequential(
            #     nn.Conv2d(32, 32, kernel_size=1, groups=1, bias=False),
            #     nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=False),
            #     nn.Conv2d(32, 64, kernel_size=3, padding=1, groups=1, bias=False),
            #     nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
            #     nn.MaxPool2d(kernel_size=2, stride=2)
            # ),
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=1, groups=1, bias=False),
                nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=False),
                nn.Conv2d(32, 64, kernel_size=3, padding=1, groups=1, bias=False),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ),
            nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=1, groups=1, bias=False),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
                nn.Conv2d(64, 128, kernel_size=3, padding=1, groups=1, bias=False),
                nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128, bias=False),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ),
            nn.Sequential(
                nn.Conv2d(128, 128, kernel_size=1, groups=1, bias=False),
                nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128, bias=False),
                nn.Conv2d(128, 256, kernel_size=3, padding=1, groups=1, bias=False),
                nn.Conv2d(256, 256, kernel_size=3, padding=1, groups=256, bias=False),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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