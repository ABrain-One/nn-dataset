import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     nn.Conv2d(32, 32, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True),
            #     nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, groups=32, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     nn.Conv2d(128, 32, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(32)
            # )
            # ... repeat blocks for 2-4 such blocks, increasing channel counts: 32, 64, 128, 256 ...
            # Each block should have the following structure:
            # nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            # nn.BatchNorm2d(out_channels),
            # nn.ReLU(inplace=True),
            # nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, groups=out_channels, bias=False),
            # nn.BatchNorm2d(out_channels),
            # nn.ReLU(inplace=True),
            # nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            # nn.BatchNorm2d(out_channels)
            # ... make sure total param count stays under 500000 ...
            # Use prm.get('dropout', 0.0) for nn.Dropout if you add it.
        )
        # Global average pooling and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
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