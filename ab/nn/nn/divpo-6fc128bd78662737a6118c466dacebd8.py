import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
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
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net


def get_input_shape(dataset):
    # Match input shape to in_shape expectations from the task: (batch, channels, height, width)
    return (1, 3, 32, 32)


def count_params(net):
    return net.count_params()


def compute_best_lr(net, prm, valid_data):
    device = net.device
    optimizer = torch.optim.SGD(net.parameters(), lr=prm.get('base_lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion = nn.CrossEntropyLoss().to(device)
    net.to(device)
    net.train()
    optimizer.zero_grad()

    lr_finder = torch.optim.lr_scheduler.LRScheduler(
        optimizer,
        min_lr=1e-6,
        max_lr=prm.get('base_lr', 0.01) * 3,
        num_iter=100
    )
    avg_loss = 0.
    for inputs, labels in valid_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        lr_finder.step()
        avg_loss += loss.item()
    avg_loss /= len(valid_data)
    return lr_finder.optimal_lr(avg_loss)


def close_model(net):
    if net.device != 'cpu':
        net.to('cpu')
        if next(net.parameters()).is_cuda:
            torch.cuda.empty_cache()
        del net
        torch.cuda.empty_cache()