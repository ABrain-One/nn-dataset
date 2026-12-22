import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_factor):
        super().__init__()
        self.conv = nn.Sequential(
            # Pointwise convolution
            nn.Conv2d(in_channels, in_channels * expansion_factor, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expansion_factor),
            nn.ReLU6(inplace=True),
            
            # Depthwise convolution
            nn.Conv2d(in_channels * expansion_factor, in_channels * expansion_factor, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion_factor, bias=False),
            nn.BatchNorm2d(in_channels * expansion_factor),
            nn.ReLU6(inplace=True),
            
            # Pointwise convolution
            nn.Conv2d(in_channels * expansion_factor, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.res1 = InvertedResidual(32, 32, 1, 3)
        self.res2 = InvertedResidual(32, 64, 2, 3)
        self.res3 = InvertedResidual(64, 128, 2, 3)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, out_shape[0])
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))

        self.learn_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        for parameters in self.parameters():
            if parameters.dim() > 1:
                nn.init.xavier_uniform_(parameters)

        self.total_params() <= 500000

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def supported_hyperparameters(self) -> set:
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters(self) -> set:
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters(self) -> set:
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters(self) -> set:
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters(self) -> set:
        return {'lr', 'momentum', 'dropout'}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()