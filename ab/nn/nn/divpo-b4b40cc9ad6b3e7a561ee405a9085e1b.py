import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if stride != 1 or in_channels != out_channels else nn.Sequential()

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.downsample(x) + self.layer(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = Block(64, 64, stride=1)
        self.layer2 = Block(64, 128, stride=2)
        self.layer3 = Block(128, 256, stride=2)
        self.layer4 = Block(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.l1_size = 512 * 6 * 6
        self._build(in_shape, out_shape, prm)

        self.optimizer = None
        self.criteria = None

    def _build(self, in_shape: tuple, out_shape: tuple, prm: dict) -> None:
        """Use in_shape[1] if in_shape[0] == 3, else in_shape[0]"""
        self.features = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(32, 32, stride=1),
                nn.Dropout(p=prm.get('dropout', 0.0))
            ),
            nn.Sequential(
                Block(32, 64, stride=2),
                nn.Dropout(p=prm.get('dropout', 0.0))
            ),
            self.layer1,
            nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(p=prm.get('dropout', 0.0))
            ),
            self.layer2,
            nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(p=prm.get('dropout', 0.0))
            ),
            self.layer3,
            nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(p=prm.get('dropout', 0.0))
            ),
            self.layer4,
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.in_channels = 512
        self.kernel_size = 3
        self.stride = 1
        self.padding = 1
        self.dropout = prm.get('dropout', 0.0)
        self._conv_reduction = nn.Conv2d(
            self.in_channels, self.in_channels, self.kernel_size, stride=self.stride, padding=self.padding
        )
        self.layer5 = Block(self.in_channels, self.in_channels, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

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