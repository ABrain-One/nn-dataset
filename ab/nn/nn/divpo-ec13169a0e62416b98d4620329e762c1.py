import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # 1*1 Conv
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            # 3*3 Conv
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            # 1*1 Conv
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.bottleneck(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.blocks = nn.Sequential(
            Block(in_channels, 16, 1, 2),
            Block(16, 24, 2),
            Block(24, 40, 2, 4),
            Block(40, 80, 2, 8),
            Block(80, 96, 1, 3)
        )
        self.classifier = nn.Linear(96, num_classes)
        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02, a=-0.1, b=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.blocks(x)
        B = x.shape[0]
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(B, -1)
        x = self.classifier(x)
        return x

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