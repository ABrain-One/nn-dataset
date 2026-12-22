import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the in_shape convention
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.layer2 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.layer3 = nn.Sequential(
            Block(256, 512, stride=2),
            Block(512, 512)
        )
        self.layer4 = nn.Sequential(
            Block(512, 512, stride=2),
            Block(512, 512)
        )
        self.classifier = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# The value of max_channels should be based on the analysis of the input shape.
# It should not be hardcoded to a specific value like 64, 128, etc.
# Instead, it should be derived from the input shape and the architecture design constraints.

# The target number of parameters should not exceed 500000.
# You should ensure that the actual number of parameters for the constructed network does not exceed this limit.

# The provided in_shape is (batch, channels, height, width), and the target edge-friendly latency is tight.
# You should aim to keep the latency low and the model optimized for edge devices.

# The following helper function will be used to generate valid layer combinations and block sizes.
# You can use it to experiment with different layer configurations and block sizes within the parameter limit.
def get_valid_block_sizes(prm):
    block_sizes = []
    max_blocks = prm.get('max_blocks', 5)
    min_block_size = prm.get('min_block_size', 1)
    max_channels = prm.get('max_channels', 64)
    min_channels = prm.get('min_channels', 32)
    stride = prm.get('stride', 1)

    # Generate block sizes based on channel constraints
    channels = min_channels
    for _ in range(max_blocks):
        block_sizes.append(channels)
        channels = min(max_channels, channels * 2)

    # Add a final block size that matches the target channels if possible
    if channels < max_channels:
        block_sizes.append(channels)
    elif len(block_sizes) > 0:
        block_sizes[-1] += (max_channels - block_sizes[-1]) // (len(block_sizes) + 1)
        block_sizes[-1] = min(block_sizes[-1], max_channels)

    return block_sizes

# The following helper function will be used to generate valid layer combinations and block sizes.
# You can use it to experiment with different layer configurations and block sizes within the parameter limit.
def get_valid_layer_combinations(prm):
    layer_combinations = []
    max_layers = prm.get('max_layers', 5)
    min_layers = prm.get('min_layers', 1)
    max_channels = prm.get('max_channels', 64)
    min_channels = prm.get('min_channels', 32)
    stride = prm.get('stride', 1)

    # Generate layer combinations based on channel constraints
    channels = min_channels
    for _ in range(max_layers):
        layer_combinations.append(channels)
        channels = min(max_channels, channels * 2)

    # Add a final layer size that matches the target channels if possible
    if channels < max_channels:
        layer_combinations.append(channels)
    elif len(layer_combinations) > 0:
        layer_combinations[-1] += (max_channels - layer_combinations[-1]) // (len(layer_combinations) + 1)
        layer_combinations[-1] = min(layer_combinations[-1], max_channels)

    return layer_combinations

# Define a function to create a dictionary of hyperparameters that can be used in the network design.
# This function should include the 'lr', 'momentum', 'dropout', and 'max_channels' hyperparameters.
# You can use this function to create a dictionary of hyperparameters that can be used in the network design.
def create_hyperparameters(lr, momentum, dropout, max_channels):
    prm = {
        'lr': lr,
        'momentum': momentum,
        'dropout': dropout,
        'max_channels': max_channels
    }
    return prm

# You can use this function to create a dictionary of hyperparameters that can be used in the network design.
# For example, you can call it like this:
# prm = create_hyperparameters(0.01, 0.9, 0.5, 64)
# This will create a dictionary with the following structure:
# {
#     'lr': 0.01,
#     'momentum': 0.9,
#     'dropout': 0.5,
#     'max_channels': 64
# }
# You can then use this dictionary to design a network that fits within the parameter and latency constraints.

# The target number of parameters should not exceed 500000.
# You should ensure that the actual number of parameters for the constructed network does not exceed this limit.

# The following helper