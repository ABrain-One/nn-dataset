import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(identity)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.criteria = None
        self.optimizer = None
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.num_classes = out_shape[0]
        self.create_net()

    def create_net(self):
        self.features = []
        channels = self.in_shape[1]
        conv = nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1)
        bn = nn.BatchNorm2d(32)
        relu = nn.ReLU(inplace=True)
        pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.features.append(conv)
        self.features.append(bn)
        self.features.append(relu)
        self.features.append(pool)

        in_channels = 32
        for _ in range(3):
            out_channels = 32 * 2
            block = Block(in_channels, out_channels, stride=1)
            self.features.append(block)
            in_channels = out_channels

        self.features.append(pool)

        for _ in range(3):
            out_channels = 64 * 2
            block = Block(in_channels, out_channels, stride=1)
            self.features.append(block)
            in_channels = out_channels

        self.features.append(pool)

        for _ in range(5):
            out_channels = 128 * 2
            block = Block(in_channels, out_channels, stride=1)
            self.features.append(block)
            in_channels = out_channels

        self.features.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.features = nn.Sequential(*self.features)

        self.classifier = nn.Linear(128 * 2, self.out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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