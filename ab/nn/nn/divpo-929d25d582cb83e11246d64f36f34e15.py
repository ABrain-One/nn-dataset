import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    # Block for 3x3 depth-wise convs with no activation (used after expansion)
    def __init__(self, exp_size, out_size, shrink):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(exp_size, exp_size, 3, padding=1, groups=exp_size, bias=False),
            nn.BatchNorm2d(exp_size),
            nn.Conv2d(exp_size, out_size, 1, bias=False),
            nn.BatchNorm2d(out_size)
        )
        self.pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.conv = nn.Conv2d(out_size, out_size, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_size)
        self.shrink = shrink

    def forward(self, x):
        x = self.depthwise(x)
        if self.shrink:
            x = self.pool(x)
        x = self.conv(x)
        x = self.bn(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, False),
            nn.ReLU(inplace=True),
            Block(32, 32, False),
            nn.ReLU(inplace=True),
            Block(32, 64, True),
            nn.ReLU(inplace=True),
            Block(64, 64, False),
            nn.ReLU(inplace=True),
            Block(64, 64, False),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.classifier = nn.Linear(64, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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