import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

class Residual(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, shortcut=True):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels, stride)
        self.conv2 = conv_bn(out_channels, out_channels)
        self.shortcut = shortcut and stride == 1 and in_channels == out_channels
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        if self.shortcut:
            out += x
        return self.act(out)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.features = nn.Sequential(
            conv_bn(in_channels, 32, stride=2, leaky=0.1),
            conv_bn(32, 32, leaky=0.1),
            conv_bn(32, 64, stride=2, leaky=0.1),
            conv_bn(64, 64, leaky=0.1),
            conv_bn(64, 128, stride=2, leaky=0.1),
            conv_bn(128, 128, leaky=0.1),
            nn.Conv2d(128, 1024, 3, stride=2, padding=0, bias=False),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )
        self.classifier = nn.Linear(1024, out_shape[0])

        self.device = device
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0),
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'weight_decay'}


# Non-Trainable Hyperparameter-based Class (if required by the evaluator)
class TrainConfig:
    def __init__(self, prm):
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.weight_decay = prm.get('weight_decay', 0.0)
        self.dropout = prm.get('dropout', 0.3)