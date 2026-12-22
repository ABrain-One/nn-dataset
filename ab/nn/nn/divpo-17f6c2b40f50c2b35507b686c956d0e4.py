import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        C = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # tchannels
            nn.Conv2d(in_channels, C, 1, 1, 0, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU6(inplace=True),
            # tdepthwise
            nn.Conv2d(C, C, 3, stride, 1, groups=C, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU6(inplace=True),
            # tpointwise
            nn.Conv2d(C, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(in_channels=32, out_channels=16, stride=1, expand_ratio=3),
            InvertedResidual(in_channels=16, out_channels=24, stride=2, expand_ratio=4),
            InvertedResidual(in_channels=24, out_channels=32, stride=1, expand_ratio=6),
            nn.MaxPool2d(2),
            InvertedResidual(in_channels=32, out_channels=64, stride=2, expand_ratio=4),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=prm.get('dropout', 0.0))
        )
        self.classifier = nn.Linear(64 * 6 * 6, out_shape[0])

    def forward(self, x):
        x = self.features(x)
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