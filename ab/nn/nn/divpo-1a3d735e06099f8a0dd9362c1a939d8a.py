import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # should be 3 for RGB
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            InvertedResidual(32, 32, 1, 6),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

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

    def __add__(self, other):
        return torch.add(self, other)
    def __sub__(self, other):
        return torch.subtract(self, other)
    def __mul__(self, other):
        return torch.multiply(self, other)
    def __truediv__(self, other):
        return torch.divide(self, other)
    def __floordiv__(self, other):
        return torch.divide(self, other, rounding_mode='floor')
    def __pow__(self, other):
        return torch.pow(self, other)
    def __abs__(self):
        return torch.abs(self)
    def __neg__(self):
        return torch.neg(self)
    def __exp__(self):
        return torch.exp(self)
    def __log__(self):
        return torch.log(self)
    def __relu__(self):
        return torch.relu(self)
    def __sigmoid__(self):
        return torch.sigmoid(self)
    def __tanh__(self):
        return torch.tanh(self)
    def __elu__(self):
        return torch.elu(self)
    def __leaky_relu__(self):
        return torch.nn.functional.leaky_relu(self, negative_slope=0.01)
    def __softplus__(self):
        return torch.nn.functional.softplus(self)
    def __softsign__(self):
        return torch.nn.functional.softsign(self)
    def __sqrt__(self):
        return torch.sqrt(self)
    def __log_sigmoid__(self):
        return torch.log_sigmoid(self)
    def __log_softmax__(self):
        return torch.log_softmax(self)