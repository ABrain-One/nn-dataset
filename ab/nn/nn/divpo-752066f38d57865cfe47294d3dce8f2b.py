import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.features = nn.Sequential(
            Block(in_channels),
            nn.MaxPool2d(2, 2),
            Block(in_channels),
            nn.MaxPool2d(2, 2),
            Block(in_channels),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        mid_channels = 64
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_channels * 6 * 6, mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, num_classes),
        )

        self.learning_rate = prm.get('lr', 0.025)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.025),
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

    def __repr__(self):
        return f'Net(learning_rate={self.learning_rate}, momentum={self.momentum})'
## UNIQUE DO NOT REPEAT ##