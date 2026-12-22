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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(Block, 32, 32, 3, stride=1)
        self.layer2 = self.make_layer(Block, 32, 64, 4, stride=2)
        self.layer3 = self.make_layer(Block, 64, 128, 6, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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

    def get_penalty(self, prm):
        weight_decay = prm.get('weight_decay', 0.0)
        if not weight_decay:
            return 0.0, {}
        decay = sum(p.nelement() * p.abs().sum().item() for p in self.parameters() if p.requires_grad)
        return weight_decay, {"decay": decay}

def check_shape(prm):
    return "in_shape" in prm and isinstance(prm["in_shape"], (list, tuple)) and len(prm["in_shape"]) in [3, 4]

def get_unique_name():
    return "EdgeEfficientNet"

def get_best_hyperparams(prm):
    lr = prm.get("lr", 0.01)
    momentum = prm.get("momentum", 0.9)
    return {"lr": lr, "momentum": momentum}

def train_setup(Net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net(in_shape=prm["in_shape"], out_shape=prm["out_shape"], prm=prm, device=device)
    net.train_setup(prm)
    return net, prm

def evaluate(Net, prm, train_data, test_data):
    net, prm = train_setup(Net, prm)
    if not test_data:
        return {"accuracy": 0.0}
    net.learn(train_data)
    test_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_data:
            images, labels = data
            images, labels = images.to(net.device), labels.to(net.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    return {"accuracy": accuracy}

def design_model(prm):
    in_channels = 3 if len(prm["in_shape"]) == 3 else prm["in_shape"][1]
    in_shape = (in_channels, 32, 32) if in_channels != 3 else (32, 32, 3)
    prm["in_shape"] = in_shape
    prm["out_shape"] = (10,)
    prm["batch_size"] = 64
    best_params = get_best_hyperparams(prm)
    edge_eff_net = Net(in_shape=in_shape, out_shape=(10,), prm=prm, device=torch.device("cpu"))
    edge_eff_net_params = sum(p.numel() for p in edge_eff_net.parameters() if p.requires_grad)
    assert edge_eff_net_params <= 500000, "EdgeEfficientNet exceeds parameter limit."
    return edge_eff_net, best_params