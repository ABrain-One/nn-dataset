import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.expanded_channels = in_channels * expansion
        self.conv1 = nn.Conv2d(in_channels, self.expanded_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.expanded_channels)
        self.conv2 = nn.Conv2d(self.expanded_channels, self.expanded_channels, kernel_size=3, stride=stride, padding=1, groups=self.expanded_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(self.expanded_channels)
        self.conv3 = nn.Conv2d(self.expanded_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

        if stride == 1 and in_channels == out_channels:
            self.residual = nn.Sequential()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.residual(x)
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expansion=6),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1, expansion=6),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    net = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    dummy_input = torch.randn(in_shape, device=device)
    prm['lr'] = 0.01  # Fix this hyperparameter
    prm['momentum'] = 0.9  # Fix this hyperparameter
    prm['weight_decay'] = 0.0005  # Fix this hyperparameter
    train_data = [(dummy_input, torch.zeros(in_shape[0], dtype=torch.long, device=device))]
    max_params = 500000
    best_channels = None
    best_params = 0

    for channels in range(16, 64, 4):
        in_channels = channels if isinstance(in_shape, tuple) and len(in_shape) == 3 else 3
        in_shape_with_channels = (in_channels, *in_shape[1:]) if isinstance(in_shape, tuple) else (in_channels, in_shape[1], in_shape[2])
        net = Net(in_shape_with_channels, out_shape=(10,), prm=prm, device=device)
        total_params = count_params(net)
        if total_params <= max_params and total_params > best_params:
            best_params = total_params
            best_channels = channels
        net = None

    return best_channels

def _find_optimal_channels(in_shape, out_shape, prm, device):
    best_channels = get_best_channels(in_shape, prm, device)
    in_channels = best_channels if isinstance(in_shape, tuple) and len(in_shape) == 3 else 3
    in_shape_with_channels = (in_channels, *in_shape[1:]) if isinstance(in_shape, tuple) else (in_channels, in_shape[1], in_shape[2])
    return in_shape_with_channels, out_shape, prm

def train_prepare(net, in_shape, out_shape, prm, device):
    in_shape, out_shape, prm = _find_optimal_channels(in_shape, out_shape, prm, device)
    net(in_shape)
    net.train_setup(prm)
    return net

def supported_hyperparameters():
    return {'lr', 'momentum'}