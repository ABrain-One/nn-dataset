import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU6(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = Block(32, 32, 2)
        self.layer2 = self._make_layer(32, 32, 3, 1, 2)
        self.layer3 = self._make_layer(32, 64, 2, 1, 2)
        self.layer4 = self._make_layer(64, 128, 2, 1, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion):
        layers = [Block(in_channels, out_channels, stride, expansion)]
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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
            self.optimizer.step()

    def get_complexity(self):
        params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return params

def check_budget(net, prm):
    if 'complexity' in prm:
        return net.get_complexity() <= int(prm['complexity'])
    return True

def select_hyperparameters(prm):
    return prm

def validate_hyperparameters(prm):
    return prm

def design_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)

    # Generate a random temporary prm for validation
    temp_prm = {
        'lr': torch.tensor(0.0).uniform_(0.001, 0.1).item(),
        'momentum': torch.tensor(0.0).uniform_(0.8, 0.999).item()
    }

    # Validate and select final hyperparameters
    valid_prm = validate_hyperparameters(temp_prm)
    final_prm = select_hyperparameters(valid_prm)

    # Check budget before configuring the network
    if not check_budget(net, final_prm):
        raise ValueError("The proposed network parameters exceed the complexity budget.")

    # Configure the network with the final chosen hyperparameters
    net.train_setup(final_prm)

    # Get the complexity after potential changes (e.g., batchnorm)
    net.get_complexity()

    # Get the actual parameter count
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if params > int(prm['complexity']):
        # If the model is too large, prune it down to meet the budget
        pruning_rate = params / int(prm['complexity'])
        for m in net.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                weight = m.weight
                fan_in = weight.shape[1]
                prune_size = int(fan_in * pruning_rate)
                if prune_size > 0:
                    # Randomly select prune_size weights to prune
                    idxs = torch.randperm(fan_in)[:prune_size]
                    m.weight.data = m.weight.data[:, idxs]
        params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    return net