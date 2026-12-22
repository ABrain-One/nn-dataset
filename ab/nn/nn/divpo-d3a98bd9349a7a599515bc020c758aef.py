import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. Block(32, 32, 3, 1, 1, 1),
            # ... (repeat Block or similar for 5-10 times)
            # Never replicate the whole block class here,
            # instead use it as a module and define here
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Optional: define Block or similar helper here (if needed by the design)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expansion):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels * expansion)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels * expansion, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x

# Calculate the number of parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

Net = Net
param_count = 0
try:
    in_shape = (3, 32, 32)  # Example input shape for CIFAR-100
    out_shape = (100,)  # Example output shape for 100 classes
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0001,
        'dropout': 0.4
    }
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    param_count = count_parameters(net)
except NameError as e:
    print(f"Error: {e}")
print(f"Total Parameters: {param_count}")