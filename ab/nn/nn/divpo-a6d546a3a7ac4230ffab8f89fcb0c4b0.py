import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64)
        )
        self.features = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten()
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for p in self.parameters():
            nn.init.normal_(p, mean=0, std=0.1)

        self.to_device(prm, device)

    def to_device(self, prm, device):
        self.device = device
        self.to(device)
        self.criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        params = self.parameters()
        lr = prm['lr'] if 'lr' in prm else 0.01
        momentum = prm['momentum'] if 'momentum' in prm else 0.9
        self.optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = nn.functional.relu(x, inplace=True)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to_device(prm, self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)