import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        mid_channels = in_channels * expansion
        self.use_shortcut = stride != 1 or in_channels != out_channels
        self.shortcut = nn.Identity()
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        if self.use_shortcut:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int], out_shape: tuple[int, int], prm: dict[str, float], device: torch.device):
        super().__init__()
        self.device = device
        self.num_classes: int = out_shape[-1]
        self.in_channels: int = in_shape[1]
        self.stem: nn.Module = nn.Conv2d(self.in_channels, 16, kernel_size=7, stride=2, padding=3)
        self.relu: nn.Module = nn.ReLU(inplace=True)
        self.pool: nn.Module = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        features: list[nn.Module] = []
        features += [
            Block(16, 64, stride=1, expansion=1),
            Block(64, 128, stride=2, expansion=4),
            Block(128, 256, stride=2, expansion=4),
            Block(256, 512, stride=2, expansion=4),
            Block(512, 1024, stride=1, expansion=1)
        ]
        features += [Block(1024, 1024, stride=1, expansion=1)]
        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, self.num_classes)
        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm: dict[str, float]):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()