import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            Block(in_channels, 32, stride=1),
            Block(32, 32, stride=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=1),
            Block(64, 64, stride=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=1),
            Block(128, 128, stride=1),
            nn.MaxPool2d(2, 2)
        )
        self.block1 = nn.Sequential(
            Block(128, 256, stride=1),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            Block(256, 512, stride=1),
            nn.MaxPool2d(2, 2)
        )
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = nn.Linear(512 * 6 * 6, 4096)
        self.fc2 = nn.Linear(4096, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = torch.relu(x)
        x = nn.functional.dropout(x, p=0.5, training=self.training)
        x = self.fc2(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'dropout': 0.3
}

def make_model():
    model = Net(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm=parameters,
        device=torch.device('cpu')
    )
    assert sum(p.numel() for p in model.parameters()) <= 500000
    return model