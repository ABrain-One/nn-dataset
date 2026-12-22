import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_even(x):
    return x % 2 == 0

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=dilation, dilation=dilation)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dilation = 1
        self.use_batchnorm = True
        self.dropout_p = prm.get('dropout', 0.0)
        self.depth = 10
        self.block_depth = 2
        self.num_blocks = 1
        self.kernel_size = 3

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.blocks = self._make_blocks(64, 64, self.num_blocks, self.kernel_size)
        self.blocks2 = self._make_blocks(64, 128, self.num_blocks, self.kernel_size)
        self.blocks3 = self._make_blocks(128, 256, self.num_blocks, self.kernel_size)
        self.blocks4 = self._make_blocks(256, 512, self.num_blocks, self.kernel_size)
        self.blocks5 = self._make_blocks(512, 512, self.num_blocks, self.kernel_size)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_blocks(self, in_channels, out_channels, num_blocks, kernel_size):
        layers = []
        for i in range(num_blocks):
            layers.append(Block(in_channels, out_channels, kernel_size=kernel_size))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.blocks2(x)
        x = self.blocks3(x)
        x = self.blocks4(x)
        x = self.blocks5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            self.optimizer.step()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_even(x):
    return x % 2 == 0

def calculate_even_factors(n):
    factors = []
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0 and check_even(i):
            factors.append(i)
    return factors

def calculate_odd_factors(n):
    factors = []
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0 and not check_even(i):
            factors.append(i)
    return factors

def calculate_prime_factors(n):
    factors = []
    while n % 2 == 0:
        factors.append(2)
        n = n // 2
    for i in range(3, int(n ** 0.5) + 1, 2):
        while n % i == 0:
            factors.append(i)
            n = n // i
    if n > 2:
        factors.append(n)
    return factors

def calculate_factors(n):
    return calculate_even_factors(n) + calculate_odd_factors(n)

def calculate_prime_factors_with_multiplicity(n):
    factors = {}
    while n % 2 == 0:
        factors[2] = factors.get(2, 0) + 1
        n = n // 2
    for i in range(3, int(n ** 0.5) + 1, 2):
        while n % i == 0:
            factors[i] = factors.get(i, 0) + 1
            n = n // i
    if n > 2:
        factors[n] = factors.get(n, 0) + 1
    return factors

def calculate_factors_with_multiplicity(n):
    return calculate_even_factors_with_multiplicity(n) + calculate_odd_factors_with_multiplicity(n)

def calculate_even_factors_with_multiplicity(n):
    factors = {}
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0 and check_even(i):
            factors[i] = factors.get(i, 0) + 1
            if i != n // i:
                factors[n // i] = factors.get(n // i, 0) + 1
    return factors

def calculate_odd_factors_with_multiplicity(n):
    factors = {}
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0 and not check_even(i):
            factors[i] = factors.get(i, 0) + 1
            if i != n // i:
                factors[n // i] = factors.get(n // i, 0) + 1
    return factors

def calculate_factors_with_multiplicity(n):
    return calculate_even_factors_with_multiplicity(n) + calculate_odd_factors_with_multiplicity(n)

def calculate_prime_factors_with_multiplicity(n):
    factors = {}
    while n % 2 == 0:
        factors[2] = factors.get(2, 0) + 1
        n = n // 2
    for i in range(3, int(n ** 0.5) + 1, 2):
        while n % i == 0:
            factors[i] = factors.get(i, 0) + 1
            n = n // i
    if n > 2:
        factors[n] = factors.get(n, 0) + 1
    return factors

def calculate_factors_with_multiplicity(n):
    return calculate_even_factors_with_multiplicity(n) + calculate_odd_factors_