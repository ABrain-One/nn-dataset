import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1, kernel_size=3, padding=1, dilation=1, groups=1, act_layer=nn.ReLU):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand_ratio = expand_ratio
        self.conv1 = nn.Conv2d(in_channels, out_channels * expand_ratio, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels * expand_ratio)
        self.act1 = act_layer(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * expand_ratio, out_channels, kernel_size, padding=padding, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = act_layer(inplace=True)

        self.use_res_connect = self.stride == 1 and in_channels == out_channels

    def forward(self, x):
        if self.expand_ratio != 1:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.act1(out)
        else:
            out = x

        out = self.conv2(out)
        out = self.bn2(out)

        if self.use_res_connect:
            out = out + x

        return self.act2(out)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(in_channels, 32, stride=2, expand_ratio=2),
            Block(32, 32, stride=1, expand_ratio=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, num_classes)
        )
        self.to(device)
        for p in self.parameters():
            nn.init.normal_(p, mean=0.0, std=0.02)
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def forward(self, x):
        return self.features(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()