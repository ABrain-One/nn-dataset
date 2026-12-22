import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expand = in_channels != out_channels or stride != 1
        hidden_dim = expansion * in_channels if self.expand else in_channels
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act = nn.ReLU6(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, hidden_dim // 4, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim // 4, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )
        self.downsample = nn.Sequential() if in_channels == out_channels and stride == 1 else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        x_residual = x
        if self.expand:
            x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x_se = self.se(x)
        x = x.mul(x_se)
        x = self.bn3(self.conv3(x))
        x = x.add(self.downsample(x_residual))
        return self.act(x)

class Net(torch.nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.drop_rate = prm.get('dropout', 0.0)
        self.classes = out_shape[0]
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            Block(128, 128, 2)
        )

        self.block1 = nn.Sequential(Block(128, 256, 2), Block(256, 256))
        self.block2 = nn.Sequential(Block(256, 512, 2), Block(512, 512))
        self.block3 = nn.Sequential(Block(512, 512), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(self.drop_rate))

        self.classifier = nn.Linear(512, self.classes)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.relu6(x, inplace=True)
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.block1(x)
        x = torch.nn.functional.relu6(x, inplace=True)
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.block2(x)
        x = torch.nn.functional.relu6(x, inplace=True)
        x = self.block3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()