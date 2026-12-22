import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.features = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            self.relu,
            self.maxpool,
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            self.relu,
            self.maxpool,
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            self.relu,
            self.maxpool,
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            self.relu,
            self.maxpool,
        )
        self.fc_input_size = 512 * 6 * 6
        self.classifier = nn.Sequential(
            nn.Linear(self.fc_input_size, 4096),
            nn.ReLU(inplace=True),
            self.dropout,
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            self.dropout,
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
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
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0001
}

def check_shape(inp):
    s = torch.zeros(1, *inp).half().to(device='cuda', non_blocking=True)
    net.to('cuda')
    return net(s).shape

device = 'cuda'
net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=parameters, device='cuda')

# Target flops <= 500000: simplify/prune as much as possible.
# If not reached, try to add residual connections (e.g.
# F(x) = x + Net(x) where x is the small input).

# Example of a valid shape after layers (must be one of these):
# >>> inp = torch.rand(32, 3, 32, 32)
# >>> for _ in range(10):
# >>>     inp = net.forward(inp)
# >>> inp.shape
# torch.Size([32, 10, 32, 32])
# >>> for _ in range(10):
# >>>    inp = net.forward(inp)
# >>> inp.shape
# torch.Size([32, 10, 32, 32])
# >>> for _ in range(10):
# >>>    inp = net.forward(inp)
# >>> inp.shape
# torch.Size([32, 10, 32, 32])

# Try to keep output N×C×32×32. Tuning to get closer to 32×32
# and keeping enough channels (> 32) for upsample or resize
# avgpool/globalavgpool or maxpool2d(2,2) is allowed.