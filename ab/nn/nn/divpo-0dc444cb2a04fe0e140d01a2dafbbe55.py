import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.blocks = nn.Sequential(
            Block(256, 256, kernel_size=3, padding=1),
            Block(256, 256, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )
        self.to_channels = 256
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

# This is the first time we are loading in_shape from the dataset.
# Normally we would define a dummy Net and have it called with a batch from the dataset,
# but since we are also given the in_shape we can just derive the channels from that.
def train_setup(self, prm):
    self.device = 'cpu'
    self.model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=self.device)
    self.data_loader = None
    self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
def learn(self, train_data):
    for inputs, labels in train_data:
        self.model.learn(train_data)
    self.model.train_setup(prm={})

# Edge-friendly training for a few epochs.
def train_epoch(self, model, train_loader, epoch):
    model.train()
    for inputs, labels in train_loader:
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = model(inputs)
        loss = self.criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        self.optimizer.step()