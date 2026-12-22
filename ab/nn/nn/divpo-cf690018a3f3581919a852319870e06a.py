import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )
            # ... add more blocks to reach the param limit ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels * expand_ratio, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * expand_ratio)
        self.act2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(out_channels * expand_ratio, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        if expand_ratio != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * expand_ratio, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels * expand_ratio)
            )
        else:
            self.skip = nn.Sequential()

    def forward(self, x):
        if not self.use_res_connect:
            x = self.act1(self.bn1(self.conv1(x)))
        else:
            x = self.bn1(self.conv1(x))

        x = self.act2(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))

        x = x + self.skip(x)
        return x