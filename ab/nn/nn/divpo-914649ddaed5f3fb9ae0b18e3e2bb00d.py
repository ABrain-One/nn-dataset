import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128)
        )
        self.classifier = nn.Linear(128, num_classes)

        self._init_weights()
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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


# Additional Edge-Friendly Activation Function (for edge-compatibility)
class HSwish(nn.Module):
    def __init__(self, inplace: bool = False):
        super(HSwish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return x * F.relu6(x + 3, inplace=self.inplace) / 6


# Add a new EdgeBlock to the architecture
class EdgeBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.hswish = HSwish()

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        x = self.hswish(x)
        return x


# Improved Block (add to design)
class ImprovedBlock(Block):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, edge_aware=False):
        super().__init__(in_channels, out_channels, stride, expansion)
        self.edge_aware = edge_aware
        if self.edge_aware:
            self.edge_block = EdgeBlock(out_channels, out_channels)

    def forward(self, x):
        x = super().forward(x)
        if self.edge_aware:
            edge_features = self.edge_block(x)
            x = x + edge_features
        return x

# Auto-generated, specialized training accelerator
class TrainEngine:
    def __init__(self, model, loss_func, optim, device):
        self.model = model.to(device)
        self.loss_func = loss_func
        self.optimizer = optim
        self.device = device
        self.model.train()

    def update(self, batch):
        inputs, labels = batch
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.loss_func(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

    def get_loss(self, batch):
        with torch.no_grad():
            inputs, labels = batch
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            loss = self.loss_func(outputs, labels)
        return loss.item()

    def train_dataset(self, dataset):
        self.model.train()
        for data in dataset:
            self.update(data)

    def test_dataset(self, dataset):
        self.model.eval()
        total_loss = 0
        for data in dataset:
            total_loss += self.get_loss(data)
        return total_loss / len(dataset)

    def train_epoch(self, dataset, max_time=1.0):
        start_time = time.perf_counter()
        while time.perf_counter() - start_time < max_time:
            self.train_dataset(dataset)
        return self.test_dataset(dataset)

# This function should create a new network graph (not just a block).
# It must take the following parameters:
#   - in_shape: (C, H, W) 1-2 channel images
#   - out_shape: (N, class_count)
#   - prm: dict with "lr", "momentum" and optionally "weight_decay"
#   - device: target device (CPU, CUDA, etc.)
# It must generate and return a whole network, including:
#   - 1+ modules or classes from this specification
#   - all needed helper classes/blocks (if you need them, they are in the block list)
#   - an optimizer target (e.g. Net, TrainBlock, or other class in this spec)
#   - NO RUNNABLE CODE: all logic must be inside the returned class
# Any equivalent global or non-class functions (e.g. helpers) must be removed.

# NOW TURN YOUR ATTENTION TO THE AUTOMATIC DIFFERENTIATION PROBLEM:
# The goal is to implement a single method in the returned class that:
#   - returns a loss function after any possible forward pass