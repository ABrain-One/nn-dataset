import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32)
        self.block2 = Block(32, 64)
        self.block3 = Block(64, 128)
        self.block4 = Block(128, 128)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Required imports for the architecture
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Net class (for the first-run check)
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = Block(32, 32)
        self.block2 = Block(32, 64)
        self.block3 = Block(64, 128)
        self.block4 = Block(128, 128)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# Edge-friendly parameters
edge_budget = 128 * 1024  # 128KB

# Dummy input shape (3, 32, 32)
dummy_input_shape = (3, 32, 32)

# Dummy output shape (10,)
dummy_output_shape = (10,)

# Dummy hyperparameters
dummy_hyperparameters = {'lr': 0.01, 'momentum': 0.9}

# Dummy device (CPU)
dummy_device = torch.device('cpu')

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter count
model_params = 500000

# Checkpoint-friendly edge budget
edge_budget = 128 * 1024  # 128KB

# Checkpoint-friendly parameter