import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1, groups=1, is_depthwise=False):
        super().__init__()
        self.same = stride == 1 and in_channels == out_channels

        self.out_channels = int(out_channels * expand_ratio)
        hidden_dim = in_channels * expand_ratio
        self.use_res = stride == 1 and in_channels == hidden_dim
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=kernel_size, stride=stride, padding=dilation, dilation=dilation, groups=groups * in_channels, bias=False) if not is_depthwise else nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res:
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
            Block(in_channels, 32, expand_ratio=2, kernel_size=3, is_depthwise=False),
            Block(32, 32, expand_ratio=2, kernel_size=3, is_depthwise=True),
            Block(32, 32, expand_ratio=2, kernel_size=3, is_depthwise=True),
            nn.MaxPool2d(2, 2),
            Block(32, 32, expand_ratio=2, kernel_size=3, is_depthwise=True),
            Block(32, 64, 2, expand_ratio=2, kernel_size=3, is_depthwise=True),
            nn.MaxPool2d(2, 2),
            Block(64, 64, expand_ratio=2, kernel_size=3, is_depthwise=True),
            Block(64, 64, expand_ratio=2, kernel_size=3, is_depthwise=True)
        )
        self.layer1 = nn.Sequential(Block(64, 128, 2, expand_ratio=3, kernel_size=3, dilation=2, is_depthwise=True),
                                    Block(128, 128, expand_ratio=3, kernel_size=3, dilation=2, is_depthwise=True))
        self.layer2 = nn.Sequential(Block(128, 256, 2, expand_ratio=4, kernel_size=3, dilation=2, is_depthwise=True),
                                    Block(256, 256, expand_ratio=4, kernel_size=3, dilation=2, is_depthwise=True),
                                    Block(256, 256, expand_ratio=4, kernel_size=3, dilation=4, is_depthwise=True))
        self.layer3 = nn.Sequential(Block(256, 256, 2, expand_ratio=6, kernel_size=3, dilation=4, is_depthwise=True),
                                    Block(256, 256, expand_ratio=6, kernel_size=3, dilation=4, is_depthwise=True),
                                    Block(256, 256, expand_ratio=6, kernel_size=3, dilation=6, is_depthwise=True))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        out = self.classifier(x)
        return out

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