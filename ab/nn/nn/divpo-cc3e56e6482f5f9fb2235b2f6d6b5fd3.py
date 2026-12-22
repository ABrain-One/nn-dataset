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
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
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
        x = self.avg_pool(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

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

def check_shape(prm):
    return True

def get_regularization_term(prm):
    if prm is None:
        return 0.0
    return prm.get('weight_decay', 0.0) * sum(p.norm(p) for p in Net.parameters())

def train_setup(prm):
    device = torch.device('cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model, get_regularization_term(prm)

def learn(train_data, prm):
    model, _ = train_setup(prm)
    model.learn(train_data)
    return model

def infer_shape(in_shape):
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))
    with torch.no_grad():
        x = torch.zeros(in_shape)
        x = x.to(torch.device('cpu'))
        y = model(x)
    return y.shape

def get_memory_constraint(in_shape):
    max_memory = 500000  # 500kB constraint
    max_memory_mb = max_memory * 1.0 / 1024 / 1024
    return max_memory_mb, max_memory_mb / 2  # use half for convolution memory budget

def get_conv_params(in_channels, out_channels, kernel_size, stride, padding):
    # Estimate memory consumption of a single convolution layer
    # This is a simplification and may not reflect GPU memory allocation details.
    # The actual memory footprint may be larger due to padding and internal buffers.
    # Use this to estimate the maximum number of layers in the network.
    param_count = in_channels * out_channels * kernel_size * kernel_size
    return param_count * 4  # assume 4 bytes per parameter

def get_total_params(in_shape, out_shape, prm):
    max_memory, _ = get_memory_constraint(in_shape)
    in_channels = in_shape[1]  # channels-first (C, H, W)
    out_channels = out_shape[0]
    max_conv_params = max_memory / 4  # estimate maximum parameters for convolution layers
    max_fc_params = max_memory / 4  # estimate maximum parameters for fully-connected layers
    total_params = 0
    layers = []
    in_channels = in_shape[1]  # channels-first (C, H, W)
    prev_channels = in_channels
    for i in range(5):  # limit layer count to 5 for edge-friendly size
        out_channels = prev_channels // 2 if i > 0 else prev_channels
        layers.append((prev_channels, out_channels))
        total_params += get_conv_params(prev_channels, out_channels, 3, 1, 1)
        prev_channels = out_channels
        if total_params >= max_conv_params:
            break
    total_params += max_fc_params  # add room for fully-connected layers
    total_params *= 1.2  # add 20% for optimizer parameters
    return int(total_params)

def design_model(in_shape, out_shape, prm):
    max_params = 500000
    pruned_layers = []
    in_channels = in_shape[1]  # channels-first (C, H, W)
    num_classes = out