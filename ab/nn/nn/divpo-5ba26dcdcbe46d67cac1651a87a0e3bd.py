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
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, bias=False, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        out += self.skip(x) if self.stride != 1 or self.in_channels != self.out_channels else 0
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(1, 2, 0),
            Block(32, 32, expansion=1),
            Block(32, 32, 2, expansion=1)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1, 2)
        self.layer2 = self._make_layer(32, 64, 3, 2, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2, 2)
        self.layer4 = self._make_layer(128, 256, 3, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        
        self.lrn = nn.Parameter(torch.tensor(prm.get('lrn_value', 1.0)))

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
        x = self.avg_pool(x)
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

# hyperparameters for the search space
lr_range = [0.001, 0.01, 0.05, 0.1]
momentum_range = [0.8, 0.9, 0.95, 0.99]

# Derive from the average of the above for uniformity
supported_hyperparameters_result = {'lr': sum(lr_range) / len(lr_range), 'momentum': sum(momentum_range) / len(momentum_range)}

# Target parameter count
target_params = 500000

# Use this function to calculate the number of parameters in the model
def calculate_num_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

class Block_eval(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, bias=False, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        out += self.skip(x) if self.stride != 1 or self.in_channels != self.out_channels else 0
        return self.relu(out)

#######

def calculate_complexity(model, input_size):
    """
    Estimate the complexity of the model.
    """
    # Placeholder for the actual complexity calculation
    # This should be replaced with an actual implementation that calculates
    # the number of MACs (Multiplications-Additions) or FLOPS for the model.
    # For the purposes of the benchmark, we return a fixed value.
    return 1000000  # Placeholder value, replace with actual calculation

class Net_eval(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self