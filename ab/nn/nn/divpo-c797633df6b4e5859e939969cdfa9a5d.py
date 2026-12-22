import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            Block(32),
            Block(32),
            Block(32),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(p=0.5),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes)
        )

        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        return self.features(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_strict(self):
        return {'lr', 'momentum'}
    def strict_prm(self, prm):
        hp = 'momentum' if 'momentum' in prm else 'lr'
        return {hp: prm[hp]}

    def get_dropout(self):
        return 0.5

    def get_weight_decay(self, prm):
        return prm.get('weight_decay', 0.0)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_lr(self, prm):
        return prm.get('lr', 0.01)

    def get_criterion(self):
        return nn.CrossEntropyLoss()

    def get_optimizer(self):
        return torch.optim.SGD

    def get_parameters(self):
        return self.features.parameters()

    def get_input_shape(self):
        return (3, 32, 32)

    def get_value(self, x):
        return (x - 0.5) / 0.5

    def get_value_reverse(self, x):
        return x * 0.5 + 0.5

    def get_value_first(self, x):
        return (x - 0.5) / 0.5

    def get_value_first_reverse(self, x):
        return x * 0.5 + 0.5

    def get_channels(self):
        return 3

    def get_width(self):
        return 32

    def get_height(self):
        return 32

    def get_depth(self):
        return 3

    def get_classes(self):
        return 10

    def get_class_to_idx(self):
        return {'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4, 'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9}

    def get_train_transform(self):
        return nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(64, 10),
            nn.Softmax(dim=1)
        )

    def get_test_transform(self):
        return nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 10),
            nn.Softmax(dim=1)
        )

    def get_train_dataset(self):
        return torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=self.get_train_transform())

    def get_test_dataset(self):
        return torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=self.get_test_transform())