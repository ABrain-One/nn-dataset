import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation='relu'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True) if activation == 'relu' else None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        
        self.features = nn.Sequential(
            Block(in_channels, 32, activation='relu'),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, num_classes)
        )
        
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def forward(self, x):
        return self.features(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(params={sum(p.numel() for p in self.parameters())})'
    def __sizeof__(self):
        return sum(t.numel() * t.element_size() for t in self.parameters())
    def __del__(self):
        if self.features:
            del self.features
        if self.criteria:
            del self.criteria
        if self.optimizer:
            del self.optimizer

    def profile(self, in_shape):
        # Compute layer dimensions for profiling
        batch_size = in_shape[0]
        channels = in_shape[1]
        height = in_shape[2]
        width = in_shape[3]

        x = torch.rand(batch_size, channels, height, width, device=self.device)
        for module in self.features:
            if isinstance(module, nn.Conv2d):
                x = module(x)
            elif isinstance(module, nn.BatchNorm2d):
                x = module(x)
            elif isinstance(module, nn.ReLU):
                x = module(x)
            elif isinstance(module, nn.Linear):
                x = module(x.flatten(1))
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                x = module(x)
            elif isinstance(module, nn.Flatten):
                x = module(x)
            x.shape[1]  # layer output channels
        return x.shape[1], x.numel()

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'weight_decay'}