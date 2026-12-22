import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self._create_body(32)
        self.features = nn.Sequential(*self.body)
        
        # Design patterns for edge-friendly architecture:
        # - Keep complexity under 500K params.
        # - Use transposed convolutions for spatial expansion (e.g., after blocks).
        # - Employ leaky ReLU/ELU for activation to reduce compute.
        # - Optimize for minimal feature map size, not excessive channels.
        
        # Classifier after avgpool to keep params below limit:
        self.classifier = nn.Linear(32 * 16 * 16, out_shape[0])
        
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = None
        
    def _create_body(self, in_channels):
        self.body = []
        in_channels_list = [in_channels]
        for k, n_out in [(3, 32), (3, 64), (3, 128), (3, 256)]:
            for _ in range(n_out // in_channels):
                self.body.append(Block(in_channels, in_channels))
                in_channels_list.append(in_channels)
            self.body.append(nn.MaxPool2d(2, 2))
            in_channels = in_channels_list[-1]
        
        # Final layer for channel reduction to keep params under limit:
        self.body.append(nn.Conv2d(in_channels, 32, 1, bias=False))
        self.body.append(nn.BatchNorm2d(32))
        
    def forward(self, x):
        x = self.stem(x)
        for module in self.features:
            x = module(x)
        x = nn.functional.adaptive_avg_pool2d(x, (16, 16))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = self.criteria.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()