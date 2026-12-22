import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     # 32 -> 32
            #     nn.Conv2d(32, 32, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True),
            #     # 32 -> 16 (stride 2)
            #     nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(16),
            #     nn.ReLU(inplace=True),
            #     # 16 -> 16
            #     nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            #     nn.BatchNorm2d(16),
            #     nn.ReLU(inplace=True),
            #     # 16 -> 32 (stride 2)
            #     nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True),
            #     # 32 -> 32
            #     nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True)
            # )
            # ... add more inverted residual blocks as needed ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, num_classes)
        )
        self.to(device)
        self.criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        params = sum(p.numel() for p in self.parameters())
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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