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
            # In the following blocks, follow the patterns of:
            # 1. Conv + BatchNorm + ReLU
            # 2. (2/3)x stride=2 MaxPool2d before each 3x3 Conv
            # 3. skip connections from earlier blocks to avoid resolution too high
            # Choose block sizes and configurations to keep params below 500000.
            # No special blocks or layer combinations (no ResNext, InvertedResidual, etc.).
            # Examples of valid block patterns (you may choose one or combine):
            #   Block(32, 32, 3, 1, 1, 1),
            #   Block(32, 64, 3, 2, 1, 1) + Block(64, 64, 3, 1, 1, 1),
            #   Block(32, 64, 3, 2, 1, 1) + SkipConnection(self.stem) +
            #   Block(64, 128, 3, 2, 1, 1) + Block(128, 128, 3, 1, 1, 1),
            # ... (rest of the layers, up to 500000 params) ...
        )
        # Adaptive AVGPOOL to ensure output is (N, C, 8, 8) for efficient classifier
        self.avgpool = nn.AdaptiveAvgPool2d((8, 8))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(32 * 8 * 8, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avgpool(x)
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