import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        self.in_height = in_shape[2]
        self.in_width = in_shape[3]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_structure(self):
        return [('features', self.features), ('classifier', self.classifier)]

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_train_batch(data_loader):
    for data in data_loader:
        yield data

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    train_data = get_train_batch(torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='../data', train=True, download=True, transform=torchvision.transforms.Compose([
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])), batch_size=128, shuffle=True))
    return net, device, train_data

def train_model(net, prm):
    net, device, train_data = train_setup(net, prm)
    net.learn(train_data)
    return net.count_params()

import torchvision

def analyze_dataset(dataset):
    import numpy as np
    data_shape = None
    label_shape = None
    for data, labels in torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False):
        if data_shape is None:
            data_shape = list(data.numpy().shape)
        if label_shape is None:
            label_shape = list(labels.numpy().shape)
        if data_shape and label_shape and len(data_shape) == 4 and len(label_shape) == 2:
            break
    return np.array(data_shape), np.array(label_shape)

def run_analysis(prm):
    prm_copy = prm.copy()
    prm_copy['epochs'] = 1
    prm_copy['lr'] = 0.01
    prm_copy['momentum'] = 0.9
    prm_copy['weight_decay'] = 0.0005
    dataset = torchvision.datasets.CIFAR10(root='../data', train=True, download=True)
    in_shape, _ = analyze_dataset(dataset)
    prm_copy['out_width'] = 6
    prm_copy['out_height'] = 6
    prm_copy['out_channels'] = 32
    return Net(in_shape, (32, 6, 6, 32), prm_copy, torch.device('cpu')), 500000

def get_epoch_size(prm):
    return 45000 // prm.get('batch_size', 64)

def train(net, prm):
    if prm is None:
        prm = {}
    prm['batch_size'] = 64
    prm['out_channels'] = 32
    prm['out_height'] = 6
    prm['out_width'] = 6
    prm['momentum'] = 0.9
    prm['weight_decay'] = 0.0005
    prm['lr'] = 0.01
    prm['epochs'] = 1
    prm['dropout'] = 0.2
    net, param_count = train_model(net, prm)
    return net, param_count, get_epoch_size(prm)