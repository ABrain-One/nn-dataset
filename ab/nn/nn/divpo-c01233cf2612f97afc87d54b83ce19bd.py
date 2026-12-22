import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1, affine=True, groups=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and expand_ratio == 1
        layers = []
        if expand_ratio != 1:
            # expand
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim, affine=affine))
            layers.append(nn.ReLU6(inplace=True))
        layers.append(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, dilation=dilation, groups=hidden_dim, padding=kernel_size // 2, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim, affine=affine))
        layers.append(nn.ReLU6(inplace=True))
        if expand_ratio != 1:
            # reduce
            layers.append(
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(out_channels, affine=affine))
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=True),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expand_ratio=4),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, expand_ratio=4, stride=2),
            Block(64, 64, expand_ratio=4),
            Block(64, 128, expand_ratio=4, stride=2),
            Block(128, 128, expand_ratio=4),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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