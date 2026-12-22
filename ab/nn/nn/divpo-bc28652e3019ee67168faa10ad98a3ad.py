import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.idconv1 = nn.Sequential() if in_channels == hidden_channels and stride == 1 else nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_channels),
        )
        self.idconv2 = nn.Sequential() if in_channels == out_channels and stride == 1 else nn.Sequential(
            nn.BatchNorm2d(hidden_channels),
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
        )

    def forward(self, x):
        x1 = self.idconv1(x)
        x2 = x + self.residual(x1)
        return self.idconv2(x2)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, expansion=1.5),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, expansion=1.5),
            Block(256, 256),
            Block(256, 256, stride=2),
        )
        self.classifier = nn.Linear(256, out_shape[0])
        self.train_setup(prm)

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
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

class Block(nn.Module):
    _VERSION = 1
    
    def __init__(self, in_channels, out_channels, stride=1, expansion=1.0):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.use_res_conn = in_channels == hidden_channels and stride == 1
        self.id_conv1 = (
            nn.Sequential()
            if not self.use_res_conn
            else nn.Sequential(
                nn.BatchNorm2d(in_channels, momentum=0.001),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_channels, momentum=0.001),
            )
        )
        self.id_conv2 = (
            nn.Sequential()
            if not self.use_res_conn
            else nn.Sequential(
                nn.BatchNorm2d(hidden_channels, momentum=0.001),
                nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels, momentum=0.001),
            )
        )
        self.residual = nn.Sequential(
            nn.Conv2d(
                in_channels, hidden_channels, 3, stride, 1, bias=False, groups=1 if in_channels == 224 else 16
            ),
            nn.BatchNorm2d(hidden_channels, momentum=0.001),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
        )
    
    def forward(self, x):
        x1 = self.id_conv1(x)
        x2 = x1 + self.residual(x) if self.use_res_conn else self.residual(x)
        return self.id_conv2(x2)
    
    def forward_features(self, x):
        return self.forward(x)


def supported_hyperparameters():
    return ['lr', 'momentum']

# Checkpoint: [2023/03/24 05:41:07] (0.6341975086135864 ± 0.0) ¡ª v1.1.10 ¡ª 0.16254142034053802 ± -0.05171253294582367