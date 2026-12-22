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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.in_channels = in_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = self.make_layer(Block, 32, 32, 3, 1)
        self.layer2 = self.make_layer(Block, 32, 64, 3, 2)
        self.layer3 = self.make_layer(Block, 64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    prm['weight_decay'] = 0.0005  # for consistency with edge-friendly models
    train_data = [(torch.rand(1, *in_shape), torch.zeros(1, dtype=torch.long)) for _ in range(2)]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    model.train_setup(prm)
    model.to(device)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        optimizer.step()
    target_params = 500000
    best_channels = None
    best_error = 1.0
    for channels in [32, 64, 128]:
        model.layer1 = model.make_layer(Block, 32, channels, 3, 1)
        model.layer2 = model.make_layer(Block, channels, channels * 2, 3, 2)
        model.layer3 = model.make_layer(Block, channels * 2, channels * 4, 3, 2)
        model.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        model.classifier = nn.Linear(channels * 4 * 6 * 6, 10)
        new_params = count_params(model)
        error = abs(new_params - target_params)
        if error < best_error:
            best_error = error
            best_channels = channels
    return best_channels

def generate_model(in_shape, out_shape, prm, device):
    prm = {k: prm[k] for k in ['lr', 'momentum']}  # keep only supported hyperparameters
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    best_channels = get_best_channels((in_channels, *in_shape[2:]), prm, device)
    print(f"Best channels: {best_channels}")
    model = Net(in_shape, out_shape, prm, device)
    model.summary = lambda: print(model)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}