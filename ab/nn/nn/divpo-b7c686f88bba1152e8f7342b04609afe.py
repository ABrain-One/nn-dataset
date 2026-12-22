import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.bottleneck(x)
        out += self.skip(x)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 96, stride=2),
            Block(96, 96),
            Block(96, 192, stride=2),
            Block(192, 192)
        )
        self.classifier = nn.Linear(192, num_classes)
        self._blocks = [self.stem]

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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


# for backward compatibility
Block = Block

# check
class TestBlock:
    def test_block_creation(self):
        block = Block(32, 32, 2)
        assert isinstance(block, Block)
        assert isinstance(block.bottleneck, nn.Sequential)
        assert isinstance(block.skip, nn.Sequential)

    def test_block_forward(self):
        batch_size = 4
        channels = 32
        height, width = 224, 224
        x = torch.rand(batch_size, channels, height, width)
        block = Block(32, 32, 2)
        y = block(x)
        assert list(y.shape) == [batch_size, 32, 112, 112]

    def test_block_stride_1(self):
        block = Block(32, 32, 1)
        assert len(block.bottleneck) == 5

    def test_block_expansion(self):
        block = Block(32, 32, 2, 2)
        assert block.bottleneck[0][0].out_channels == 64

    def test_block_identity_skip(self):
        block = Block(32, 32, 1)
        assert len(block.skip) == 0

    def test_block_3x3_skip(self):
        block = Block(64, 32, 2)
        assert isinstance(block.skip[0], nn.Conv2d)

    def test_net_creation(self):
        prm = {"lr": 0.1, "momentum": 0.9}
        device = torch.device("cpu")
        net = Net(in_shape=(3, 28, 28), out_shape=(10,), prm=prm, device=device)
        assert isinstance(net, Net)
        assert net.device == device

    def test_net_forward(self):
        net = Net(in_shape=(3, 28, 28), out_shape=(10,), prm={}, device=torch.device("cpu"))
        images = torch.randn(16, 3, 28, 28)
        with torch.no_grad():
            output = net(images)
        assert output.shape[1] == 10