import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride

        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.BatchNorm2d(in_channels, momentum=0.01, eps=1e-3),
                nn.Conv2d(in_channels, hidden_dim, 3, stride, 1, bias=False),
                nn.BatchNorm2d(hidden_dim, momentum=0.01, eps=1e-3),
                nn.Conv2d(hidden_dim, out_channels, 3, 1, 1, bias=False),
            )
        else:
            self.conv = nn.Sequential(
                nn.BatchNorm2d(in_channels, momentum=0.01, eps=1e-3),
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim, momentum=0.01, eps=1e-3),
                nn.Hardswish(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim, momentum=0.01, eps=1e-3),
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, momentum=0.01, eps=1e-3),
            nn.Hardswish(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, momentum=0.01, eps=1e-3),
            nn.Hardswish(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, momentum=0.01, eps=1e-3),
            nn.Hardswish(),
        )

        self.block_1 = InvertedResidual(32, 32, 1, 4)
        self.block_2 = InvertedResidual(32, 32, 1, 4)
        self.block_3 = InvertedResidual(32, 32, 1, 4)
        self.block_4 = InvertedResidual(32, 32, 1, 4)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.block_3(x)
        x = self.block_4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.044),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"stem={self.stem}, "
            f"block_1={self.block_1}, "
            f"block_2={self.block_2}, "
            f"block_3={self.block_3}, "
            f"block_4={self.block_4}, "
            f"avgpool={self.avgpool}, "
            f"classifier={self.classifier}"
            f")"
        )