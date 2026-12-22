import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # Build a few feature blocks
        self.block1 = Block(64, 64)
        self.block2 = Block(64, 64)
        # Classifier head
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        # Forward pass
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.to(device)

def learn(net, train_data):
    device = torch.device('cpu')
    net.learn(train_data)

def get_net():
    device = torch.device('cpu')
    prm = {'lr': 0.01, 'momentum': 0.9}
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    return net

def get_net_size(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

# Entry point for training
if __name__ == '__main__':
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device=torch.device('cpu'))
    prm = {'lr': 0.01, 'momentum': 0.9}
    train_data = [torch.randn(4, 3, 32, 32), torch.randn(4, 10)]
    learn(net, train_data)