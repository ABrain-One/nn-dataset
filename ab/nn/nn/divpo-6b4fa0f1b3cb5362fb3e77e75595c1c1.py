import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        hidden_channels = out_channels * expansion
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x) if self.stride == 1 else out
        return self.act(out)

    def fuse(self):
        self.conv1 = torch.nn.utils.fuse_conv_bn_eval(self.conv1, self.bn1)
        self.conv2 = torch.nn.utils.fuse_conv_bn_eval(self.conv2, self.bn2)
        self.conv3 = torch.nn.utils.fuse_conv_bn_eval(self.conv3, self.bn3)
        if isinstance(self.shortcut, nn.Sequential):
            self.shortcut = torch.nn.utils.fuse_conv_bn_eval(self.shortcut[0], self.shortcut[1])

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.in_resolution = (32, 32)  # CIFAR-10 images are 32x32
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.Dropout(p=self.dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expansion=6),
            nn.Dropout(p=self.dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1, expansion=4),
            nn.Dropout(p=self.dropout),
            nn.AdaptiveAvgPool2d((6, 6))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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
        # L1 weight penalty for edge-friendly training
        weight_penalty = sum(p.abs().sum() for p in self.parameters())
        return weight_penalty.item()

def check_shapes_net_edge(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    edge_in_shape = (3, 32, 32)  # edge-friendly input shape
    return model.get_penalty() < sum(s * d for s, d in zip(edge_in_shape, (1, 32, 32)))

def validate_hyperparameters(prm):
    return prm is not None and 'lr' in prm and 'momentum' in prm

def get_optimal_channels(in_channels, layer_idx):
    # Channel allocation strategy for edge-friendly training
    # Start with 16 channels for the first layer (after possible CIFAR-10 channels-first handling)
    # Then double every layer until the limit or 32 channels
    base_channels = 16
    channels = (base_channels * 2**layer_idx).clamp(max=32)
    return channels

def generate_unique_name():
    return 'EdgeFast_' + ''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=6))

def train_setup(in_shape, out_shape, prm):
    if not validate_hyperparameters(prm):
        raise ValueError('Invalid or missing hyperparameters')
    device = torch.device('cpu')
    name = generate_unique_name()
    channels = get_optimal_channels(in_shape[1], layer_idx=0) if len(in_shape) == 4 else get_optimal_channels(in_shape[0], layer_idx=0)
    in_channels = channels if len(in_shape) == 4 else channels // 2  # edge-friendly channel reduction
    in_resolution = (32, 32) if len(in_shape) == 4 else in_shape[1:]
    edge_in_shape = (in_channels, *in_resolution)
    model = Net(edge_in_shape, out_shape, prm, device)
    model.to(device)
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm['lr'],
        momentum=prm['momentum']
    )
    model.criteria = (nn.CrossEntropyLoss().to(device),)
    return model, name, edge_in_shape, check_shapes_net_edge(edge_in_shape, out_shape, prm)

def train_loop(model, train_data, val_data, prm, name, edge_in_shape):
    device = model.device
    train_dataset = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
    val_dataset = torch