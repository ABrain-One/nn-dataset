import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expansion = expansion

        self.use_residual = not self.stride and self.in_channels == self.out_channels

        self.blocks = nn.Sequential(
            nn.Conv2d(self.in_channels, self.out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU6(inplace=True),

            nn.Conv2d(self.out_channels, self.out_channels * self.expansion, 3, self.stride, 1, bias=False, groups=self.out_channels),
            nn.BatchNorm2d(self.out_channels * self.expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(self.out_channels * self.expansion, self.out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.out_channels),
        )

    def forward(self, x):
        if self.use_residual:
            return x + self.blocks(x)
        else:
            return self.blocks(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.0)
        self.emb_dim = 64

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),

            Block(32, 32, 1),
            Block(32, 32, 2),
            Block(32, 32, 1),
            Block(32, 32, 1),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),

            Block(64, 64, 1),
            Block(64, 64, 1),
            Block(64, 64, 1),
            Block(64, 64, 1),
            Block(64, 64, 2),
            Block(64, 64, 1),
            Block(64, 64, 1),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(64, self.num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
            weight_decay=0.0
        )
        self.criteria = nn.CrossEntropyLoss()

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