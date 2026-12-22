import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_prepare(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net, device

def learn(net, train_data):
    net.learn(train_data)

def get_params(net):
    return {k: v for k, v in net.state_dict().items() if k.startswith('classifier')}

def evaluate(net, val_data):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            images = images.to(net.device)
            labels = labels.to(net.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def check_device(net):
    return next(net.parameters()).device

def adjust_learning_rate(optimizer, lr_decay):
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr'] * lr_decay

def get_best_hyperparameter(net, prm):
    best_acc = 0.0
    best_lr = None
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9)
    for lr in prm['lr_range']:
        net.optimizer = optimizer
        net.optimizer.param_groups[0]['lr'] = lr
        net = net.to(check_device(net))
        for epoch in range(5):
            train_data = torch.utils.data.DataLoader(
                torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor()),
                batch_size=64, shuffle=True
            )
            learn(net, train_data)
            val_data = torch.utils.data.DataLoader(
                torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.ToTensor()),
                batch_size=64, shuffle=False
            )
            acc = evaluate(net, val_data)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
            adjust_learning_rate(optimizer, prm['lr_decay'])
    return {'lr': best_lr}

def get_input_shape(net):
    return next(iter(net.parameters())).shape

def count_params(net):
    return net.count_params()

def get_model_size(net):
    return sum(p.numel() for p in net.parameters())

in_shape = (3, 32, 32)  # (C, H, W)
out_shape = (10,)
prm = {
    'lr': [1e-3, 1e-4, 1e-2],
    'lr_range': [1e-3, 1e-2],
    'lr_decay': 0.95,
    'momentum': 0.9
}

net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))

# Derive the final layer's input channels from the input shape
in_channels = in_shape[1] if len(in_shape) == 3 else in_shape[0]
num_classes = out_shape[0]

# Design the network architecture based on the derived input channels and num_classes

# Best practice: start with several layers that consume the input channels (e.g., conv blocks)
# Then, derive the intermediate channel count and design the next layer to not exceed the total
# channel count limit (500000). Test different layer configurations to meet the parameter
# count constraint and achieve the highest accuracy within the latency budget.

# Example layer for the derived in_channels (replace with your own design):
seq = [
    nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(32),
    nn.ReLU(inplace=True)
]

# Derive the intermediate channel count based on the parameter count limit
target_params = 500000
derived_channels = (target_params // (32 * 32 * 32 + 32 + 1 * 32)) ** 0.5 // 1 * 32

# Design the next layer (max pooling or conv block) to not exceed the parameter limit
# and end with a conv layer that reduces the spatial dimensions to 8x8 (required for
# the stem to support the input shape).

# Construct the model with the derived channel count and end with a conv layer that
# reduces the spatial dimensions to