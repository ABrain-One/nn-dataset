import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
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
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.0)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers.append(Block(self.in_channels, 64, kernel_size=7, stride=2, padding=3))
        layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        # Group 1
        layers.append(Block(64, 128, kernel_size=3, stride=2, padding=1))
        layers.append(Block(128, 128, kernel_size=3, stride=1, padding=1))
        layers.append(Block(128, 256, kernel_size=3, stride=2, padding=1))
        layers.append(Block(256, 256, kernel_size=3, stride=1, padding=1))

        # Group 2
        layers.append(Block(256, 512, kernel_size=3, stride=2, padding=1))
        layers.append(Block(512, 512, kernel_size=3, stride=1, padding=1))
        layers.append(Block(512, 512, kernel_size=3, stride=1, padding=1))
        layers.append(Block(512, 512, kernel_size=3, stride=1, padding=1))

        # Group 3
        layers.append(Block(512, 512, kernel_size=3, stride=2, padding=1))
        layers.append(Block(512, 512, kernel_size=3, stride=1, padding=1))

        self._last_channels = 512
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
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

# This line will change depending on the dataset (CIFAR-10, CIFAR-100, etc.)
in_shape = (3, 32, 32)
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train(model, train_loader, val_loader, epochs):
    model.train_setup(prm)
    for epoch in range(epochs):
        model.learn(train_loader)
        correct = 0
        total = 0
        with torch.no_grad():
            for data in val_loader:
                images, labels = data
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f'Epoch {epoch+1}/{epochs}, Accuracy: {(100 * correct / total):.2f}%')

# Instantiate the Net class with the current script's name
import sys
if __name__ == '__main__':
    Net = Net
    if Net.__name__ != 'Net':
        print(f'Expected Net class in script, found {Net.__name__}')
        sys.exit(1)
    net = Net(in_shape, out_shape, prm, device)
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=100, shuffle=True)
    val_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor()), batch_size=100, shuffle=False)
    train(net, train_data, val_data, epochs=1)