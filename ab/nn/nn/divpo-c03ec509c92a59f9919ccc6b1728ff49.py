import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-96-32
            # e = 1, 32-112-64
            # e = 6, 64-176-128
            # d = 2, 128-224-256
            nn.Sequential(
                # Block 0
                nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                # Block 1
                nn.Conv2d(32, 96, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, groups=96, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                # Block 2
                nn.Conv2d(96, 112, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(112),
                nn.ReLU(inplace=True),
                # Block 3
                nn.Conv2d(112, 112, kernel_size=3, stride=1, padding=1, groups=112, bias=False),
                nn.BatchNorm2d(112),
                nn.ReLU(inplace=True),
                nn.Conv2d(112, 176, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(176),
                nn.ReLU(inplace=True),
                # Block 4
                nn.Conv2d(176, 176, kernel_size=3, stride=2, padding=1, groups=176, bias=False),
                nn.BatchNorm2d(176),
                nn.ReLU(inplace=True),
                # Block 5
                nn.Conv2d(176, 224, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(224),
                nn.ReLU(inplace=True),
                # Block 6
                nn.Conv2d(224, 224, kernel_size=3, stride=2, padding=1, groups=224, bias=False),
                nn.BatchNorm2d(224),
                nn.ReLU(inplace=True),
                # Block 7
                nn.Conv2d(224, 256, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            ),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 5000),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(5000, num_classes)
        )
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, 0, 0.01)
                nn.init.constant_(layer.bias, 0)
        self.classifier = self.layers
    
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