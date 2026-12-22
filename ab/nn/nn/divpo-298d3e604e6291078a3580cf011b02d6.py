import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def get_penalty(self):
        # Weight decay penalty for 'weight_decay' hyperparameter
        decay_weight = 0.0
        for n, p in self.named_parameters():
            if 'classifier.weight' in n:
                decay_weight += p.norm(2).sum()
        return decay_weight

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out

def check_train_device(device):
    x = torch.randn(2, 3, 32, 32, device=device)
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=device)
    y = model(x)
    return y.nelement() > 0

def train_setup(net, prm):
    device = torch.device('cpu')
    if check_train_device(device):
        net.train_setup(prm)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if check_train_device(device):
            net.train_setup(prm)
        else:
            raise Exception('Could not find a train device')
    return net, device

def get_network_volume(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def make_even(x):
    return x + (x % 2)

def get_new_params(old_params, volume, prm):
    old_volume = get_network_volume(old_params)
    diff = volume - old_volume
    diff = make_even(diff)
    layers = []
    for _ in range(int(diff / 2)):
        layers.append(nn.Conv2d(32, 32, kernel_size=3, padding=1))
    return layers

def supported_hyperparameters():
    return {'lr', 'momentum'}

def lr_range(prm):
    return [max(1e-6, prm['lr'] / 2), prm['lr'], prm['lr'] * 2]

def train_dataset(data_path):
    return torchvision.datasets.ImageFolder(root=data_path, transform=transforms.ToTensor())

def within_budget(volume):
    return volume <= 500000

def ensure_even(volume):
    return volume + (volume % 2)

def adjust_volume_to_budget(old_params, volume, prm):
    diff = volume - get_network_volume(old_params)
    diff = diff + (diff % 2)
    if diff < 0:
        diff = diff - (diff % 2)
    volume = volume - diff
    new_layers = get_new_params(old_params, volume, prm)
    return volume, new_layers

def within_budget_after_augment(new_volume, old_params, prm):
    new_volume = ensure_even(new_volume)
    budget_after_augment = new_volume + get_network_volume(old_params)
    return within_budget(budget_after_augment)

def within_budget_after_final_augment(new_volume, old_params, prm):
    new_volume = ensure_even(new_volume)
    budget_after_final_augment = new_volume + get_network_volume(old_params)
    return within_budget(budget_after_final_augment)

def train(net, prm, data_path):
    device, _ = train_setup(net, prm)
    train_dataset = train_dataset(data_path)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm['batch_size'], shuffle=True)
    old_params