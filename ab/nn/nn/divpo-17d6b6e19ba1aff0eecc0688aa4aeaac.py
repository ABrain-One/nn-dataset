import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 64),
            Block(64, 64),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [Block(in_channels, out_channels, stride=stride)]
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

# Hyperparameters for the model
lr = 0.01
momentum = 0.9

# Dummy dataset (for shapes)
dummy_input_channels = 3
dummy_input_size = (dummy_input_channels, 32, 32)
dummy_classes = (10,)

# Design constraints
params = 500000

# Dummy data for shape computation
dummy_input = torch.randn(*dummy_input_size)

# Detect input channels
in_channels = dummy_input_channels

# Calculate the number of parameters
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Target number of parameters
target_params = params

# Helper function to compute the output size of a block
def get_out_channels(block, in_channels):
    with torch.no_grad():
        x = torch.zeros(1, in_channels, 32, 32)
        return block(x).shape[1]

# Design function
def design_model(in_shape, out_shape, prm):
    device = torch.device('cpu')  # use CPU for simplicity
    in_channels = int(in_shape[1])
    num_classes = int(out_shape[0])

    # This is where you implement the architecture design
    # You should iterate over the block and add them to the model
    # Make sure the total parameters do not exceed the target
    # You can use the provided functions to compute the output channels of each block
    # The target number of parameters is params

    # This is a dummy example to show the structure
    # You need to fill in the actual design logic
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.layer1 = self._make_layer(64, 64, 2)
            self.layer2 = self._make_layer(64, 128, 2, stride=2)
            self.layer3 = self._make_layer(128, 256, 2, stride=2)
            self.layer4 = self._make_layer(256, 512, 2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
            self.classifier = nn.Linear(512 * 6 * 6, num_classes)

            # Make sure the total parameters do not exceed the target
            assert count_params(self) <= target_params, "Exceeded parameter limit."

        def _make_layer(self, in_channels, out_channels, blocks, stride=1):
            layers = []
            layers.append(Block(in_channels, out_channels, stride=stride))
            for _ in range(1, blocks):
                layers.append(Block(out_channels, out_channels))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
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
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
                self.optimizer.step()

    # Instantiate the network with the given input shape and hyperparameters
    net = Net(in_shape, out_shape, prm, device)
    return net

# This is the function that will be called by the evaluator
def create_network(in_shape, out_shape, prm):
    return