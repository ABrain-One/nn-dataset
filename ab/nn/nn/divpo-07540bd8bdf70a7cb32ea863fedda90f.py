import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_flops(self, dummy_input):
        flops = 0
        # Conv1
        flops += 32 * 3 * 32 * 32 * 3 / 1e6  # output channels, input channels, output height, output width
        flops += 32 * 32 * 32 / 1e6  # output channels, input channels, output height
        # Classifier
        flops += 4096 * 32 / 1e6  # input size, output size
        flops += 4096 * 4096 / 1e6  # input size, output size
        return flops

    def get_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net, device

def get_flops(net, dummy_input):
    return net.get_flops(dummy_input)

def get_params(net):
    return net.get_params()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_criterion():
    return nn.CrossEntropyLoss()

def get_optimizer(net, prm):
    lr = get_learning_rate(prm)
    momentum = get_momentum(prm)
    return torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)

def data_transform(in_shape):
    channels_first = len(in_shape) == 4
    in_channels = in_shape[1] if channels_first else in_shape[0]
    return nn.Sequential(
        nn.Pad(padding=(2, 2, 2, 2)),
        nn.RandomCrop(32),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]) if channels_first else nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
    )

def get_data_loader(prm):
    prm = prm or {}
    batch_size = prm.get('batch_size', 128)
    data_path = prm.get('data_path', './data')
    in_shape = (3, 32, 32)
    train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=data_transform(in_shape))
    return torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    prm = prm or {}
    flops_limit = prm.get('flops_limit', 500000)
    params_limit = prm.get('params_limit', 500000)
    if get_flops(net, torch.rand(1, *in_shape)) > flops_limit or get_params(net) > params_limit:
        raise ValueError(f'Model exceeds flops or params limit (got {get_flops(net, torch.rand(1, *in_shape))} > {flops_limit} or {get_params(net)} > {params_limit})')
    return net

def train_model(net, data_loader, criterion, optimizer, device):
    net.train()
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()