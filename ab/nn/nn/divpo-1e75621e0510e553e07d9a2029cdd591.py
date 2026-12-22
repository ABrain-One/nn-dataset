import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

    def forward(self, x):
        return self.layers(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.equiv_channels = 32
        total_params = sum(p.numel() for p in self.parameters())
        assert total_params <= 500000

        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            # 32x32x3 -> 16x16x32
            nn.Conv2d(in_channels, self.equiv_channels, kernel_size=3, stride=2, padding=1),
            # 16x16x32 -> 8x8x32
            nn.MaxPool2d(2, 2),
            # 8x8x32 -> 8x8x64
            Block(self.equiv_channels, self.equiv_channels*2),
            # 8x8x64 -> 4x4x64
            Block(self.equiv_channels*2, self.equiv_channels*4),
            # 4x4x64 -> 4x4x128
        )
        # 4x4x128 -> 1x1x128 -> 1x1xN
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.equiv_channels*4, num_classes)

        self.momentum = prm.get('momentum', 0.9)
        self.criteria = (nn.CrossEntropyLoss().to(device),)

    def forward(self, x):
        # Forward pass
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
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