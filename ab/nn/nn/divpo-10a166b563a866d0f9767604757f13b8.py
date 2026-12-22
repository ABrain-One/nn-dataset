import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual
        out = self.relu(out)
        return out

    def fuse(self):
        # Fuse batchnorm and conv to accelerate inference
        self.conv1 = torch.nn.utils.fuse_conv_bn_eval(self.block[0], self.block[1])
        self.conv2 = torch.nn.utils.fuse_conv_bn_eval(self.block[3], self.block[4])
        self.block = nn.Sequential(self.conv1, self.relu, self.conv2)
        return self

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]

        if in_channels not in [3, 6, 8]:
            raise ValueError("Unsupported in_channels")

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        layers = []
        repeat = 7 if in_channels == 8 else 6
        for _ in range(repeat):
            layers.append(ResBlock(32))
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.Flatten())

        self.feat = nn.Sequential(*layers)
        self.head = nn.Linear(32, num_classes)

        self.to_device(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = self.make_opt(prm, self.parameters(), lr=prm.get('lr', 0.01))

    def forward(self, x):
        return self.head(self.feat(self.stem(x)))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = self.make_opt(prm, self.parameters(), lr=prm.get('lr', 0.01))

    def to_device(self, device):
        self.device = device
        self.stem.to(device)
        self.feat.to(device)
        self.head.to(device)

    def make_opt(self, prm, params, lr=0.01):
        return torch.optim.SGD(params, lr=prm.get('momentum', 0.0) * 0.005 + lr, momentum=prm.get('momentum', 0.0), weight_decay=0.0005)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}