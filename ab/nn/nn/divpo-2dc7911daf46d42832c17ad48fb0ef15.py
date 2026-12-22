import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        hidden_channels = in_channels * expansion
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 4, 1, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = x * self.se(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.blocks = nn.Sequential(
            Block(in_channels, 32, 2),
            Block(32, 32),
            Block(32, 64, 2),
            Block(64, 64),
            Block(64, 96, 2),
            Block(96, 96),
            Block(96, 160, 2),
            Block(160, 160),
            Block(160, 320, 2),
            Block(320, 320)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(320, num_classes)

        self._init_weights(self.classifier)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.blocks(x)
        x = self.pool(x)
        x = x.flatten(1)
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


# A simple utility to ensure the generated model is valid
class TestModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block(32, 32)

    def forward(self, x):
        return self.block(x)

def check_module(module, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net([3, 32, 32], [10], prm, device)
    test_module = TestModule()
    test_module.to(device)

    # Generate a simple input
    input_shape = (32, 32, 3)
    x = torch.randn(2, *input_shape, device=device)

    # Run the module once before the training setup to make sure it works
    module_out = module(x)

    # Check for shape correctness
    if module_out.shape[1] not in [16, 32, 64, 128, 256]:
        raise ValueError(f"Expected the output channels to be one of [16, 32, 64, 128, 256] but got {module_out.shape[1]}")

    # Setup the net for a forward pass
    net.block = module
    net.train_setup(prm)
    net.to(device)

    # Perform a full forward pass
    net(x.to(device))

    print(f"{module.__class__.__name__} is valid.")