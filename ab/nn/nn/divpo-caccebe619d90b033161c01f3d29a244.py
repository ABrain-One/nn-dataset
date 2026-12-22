import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.bn1 = norm_layer(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = norm_layer(out_channels)
        self.act = activation_layer(inplace=True)
        self.dropout = nn.Dropout2d(drop_prob) if drop_prob > 0. else nn.Identity()

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.dropout(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            Block(64, 128, kernel_size=3, stride=2, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            Block(128, 256, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3)
        )
        self.blocks = nn.Sequential(
            Block(256, 256, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            Block(256, 256, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3),
            Block(512, 512, kernel_size=3, padding=1, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, drop_prob=0.3)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x

    def train_setup(self, prm):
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