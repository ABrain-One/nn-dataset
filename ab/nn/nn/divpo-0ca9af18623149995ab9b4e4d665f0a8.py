import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        C = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, C, kernel_size=3, stride=stride, padding=1, groups=in_channels),
            nn.BatchNorm2d(C),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(C, C, kernel_size=1),
            nn.BatchNorm2d(C),
            nn.ReLU6(inplace=True),
            # Squeeze & Excitation layers (same as in the original MobileNetV3)
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(C, C, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, out_channels, kernel_size=1),
            nn.Sigmoid()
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
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 128, 2, 6),
            InvertedResidual(128, 256, 2, 6),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.fc = nn.Linear(6 * 6 * 256, out_shape[0])
        self.train_setup(prm)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.05),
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()