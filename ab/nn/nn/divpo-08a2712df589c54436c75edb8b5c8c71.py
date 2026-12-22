import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride=1) -> None:
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes * self.expansion)

        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if hasattr(self, 'downsample'):
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    def __init__(
        self,
        block: type[BasicBlock],
        blocks: tuple[int, int, int, int],
        in_shape: tuple[int, int, int, int],
        out_shape: tuple[int],
        prm: dict[str, float],
        device: torch.device,
    ) -> None:
        super(ResNet, self).__init__()
        self.device = device
        self.in_planes = 64
        in_channels = in_shape[1]
        self.conv1 = nn.Conv2d(in_channels, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(blocks[0], 64, 1)
        self.layer2 = self._make_layer(blocks[1], 128, 2)
        self.layer3 = self._make_layer(blocks[2], 256, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256 * block.expansion, int(out_shape[0]))

        self.apply(self.weight_init)
        self.conv1 = self.conv1.to(self.device)
        self.bn1 = self.bn1.to(self.device)

    def _make_layer(self, blocks: int, out_planes: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(self.in_planes, out_planes, stride))
            self.in_planes = out_planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def weight_init(self, m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = nn.functional.avg_pool2d(x, x.size()[3])
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class Net(ResNet):
    def __init__(self, in_shape: tuple[int, int, int, int], out_shape: tuple[int], prm: dict[str, float], device: torch.device) -> None:
        super(Net, self).__init__(BasicBlock, (3, 4, 6, 3), in_shape, out_shape, prm, device)

    def train_setup(self, prm: dict[str, float]) -> None:
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

# Usage example:
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# net = Net(in_shape=(1, 32, 32, 3), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device=device)
# net.train_setup(prm={'lr': 0.01, 'momentum': 0.9})
# net.learn(train_data)