import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.in_size = (32 // 2 ** 4) * (32 // 2 ** 4)
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, int(out_shape[0]))
        )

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
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

def compute_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train_val_split(train_data):
    train_size = int(0.8 * len(train_data))
    val_size = len(train_data) - train_size
    return torch.utils.data.random_split(train_data, [train_size, val_size])

def train_setup(net, prm, device):
    net.train_setup(prm)
    net.to(device)

def get_dataset(prm):
    return torchvision.datasets.CIFAR10(
        root=prm.get('data_path', '.'),
        train=True,
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    )

def train_dataset(prm):
    dataset = get_dataset(prm)
    return train_val_split(dataset)[0]

def learn_from_dataset(net, prm, device):
    train_data = train_dataset(prm)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
    train_setup(net, prm, device)
    net.learn(train_loader)

def generate_unique_name():
    return 'edge_efficient_v' + ''.join(random.choices(string.ascii_lowercase, k=5))

def run(prm):
    device = torch.device('cpu')
    in_shape = (3, 32, 32) if 'data_shape' not in prm else prm['data_shape']
    out_shape = (10,)
    model_size = 500000
    name = generate_unique_name()
    try:
        net = Net(in_shape, out_shape, prm, device)
        model_size_current = compute_model_size(net)
        while model_size_current > model_size:
            for name, child in net.named_children():
                if isinstance(child, Block):
                    if name.endswith('_2'):
                        new_out_channels = child.conv[0].in_channels // 2
                        child.conv[0].in_channels = new_out_channels
                        child.conv[0].out_channels = new_out_channels
                        child.conv[1].in_channels = new_out_channels
                        child.conv[1].out_channels = new_out_channels
                        child.shortcut[0].in_channels = new_out_channels
                        child.shortcut[0].out_channels = new_out_channels
                        break
                    elif not name.endswith('_1'):
                        child.conv[0].in_channels //= 2
                        child.conv[0].out_channels //= 2
                        child.conv[1].in_channels //= 2
                        child.conv[1].out_channels //= 2
                        child.shortcut[0].in_channels //= 2
                        child.shortcut[0].out_channels //= 2
                        break
            model_size_current = compute_model_size(net)
        train_val_split(get_dataset(prm))
        net_final = net.to(device)
        learn_from_dataset(net_final, prm, device)
    except RuntimeError:
        print(f'Failed to train {name} on the first try.')
        return None
    return net_final

def get_model(dataset_train, prm):
    return run(prm)