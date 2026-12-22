import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise conv -> Channel shuffle -> 1x1 conv """

    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(in_channels, hidden_dim, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # sh
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.conv(x)


class Net(nn.Module):
    def __build_block__(self, in_channels, out_channels, stride):
        return Block(in_channels, out_channels, stride)

    def __init__(self, in_shape, out_shape, prm, device) -> None:
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.features = nn.Sequential(
            # (b, 3, 32, 32)
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            # (b, 32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # (b, 32, 32, 32)
            self.__build_block__(32, 32, 1),
            # (b, 32, 32, 32)
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            # (b, 32, 16, 16)
            self.__build_block__(32, 64, 2),
            # (b, 64, 16, 16)
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            # (b, 64, 8, 8)
            self.__build_block__(64, 128, 2),
            # (b, 128, 8, 8)
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        # (b, 128, 6, 6)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=False),
            nn.Linear(128 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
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