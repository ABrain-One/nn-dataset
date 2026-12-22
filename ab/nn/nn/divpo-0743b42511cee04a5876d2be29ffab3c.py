import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_structure(self):
        return [(self._get_name() or type(self).__name__), self._forward_pre_hook,
                *[(n, len(c), i[0] if isinstance(i, tuple) else i)
                  for n, c in self.named_children()
                  for i in c if not isinstance(i, (nn.Sequential, nn.ModuleList))]
                + [('classifier", 0, ' + self.classifier.__class__.__name__)]]

    def get_classifier(self):
        return self.classifier

    def set_classifier(self, block):
        if self.classifier:
            self.classifier = nn.Sequential()
        if block:
            if isinstance(block, nn.Sequential):
                self.classifier.add_module('classifier', block)
            else:
                self.classifier = block

def get_train_transform(size):
    return nn.Sequential(
        nn.Pad(padding=(4, 4, 4, 4)),
        nn.RandomCrop(size),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
    )

def get_test_transform(size):
    return nn.Sequential(
        nn.CenterCrop(size),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
    )

def learn_rate(prm):
    return prm.get('lr', 0.01)

def momentum(prm):
    return prm.get('momentum', 0.9)

def get_data_loaders(device, prm):
    train_transform = get_train_transform(32)
    test_transform = get_test_transform(32)
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 64), shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=prm.get('batch_size', 64), shuffle=False, num_workers=2)
    return train_loader, test_loader

def train_setup(net, prm):
    net.train_setup(prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to(device)
    return net, device, get_data_loaders(device, prm)

def train_loop(net, train_data, prm):
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(net.device), labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def get_structure(net):
    return net.get_structure()

def get_classifier(net):
    return net.get_classifier()

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    pruned_structure = get_structure(net)
    pruned_structure.pop(2)
    new_classifier = get_classifier(net)
    new_classifier.add_module('new_classifier', nn.AdaptiveAvgPool2d((6, 6)))
    net.set_classifier(new_classifier)
    return net, count_params(net)

def supported_hyperparameters():
    return {'lr', 'momentum'}