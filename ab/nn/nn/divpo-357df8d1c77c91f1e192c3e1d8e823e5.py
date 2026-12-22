import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise Conv + Pointwise Conv (for channel/depth multi-path) """
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = [
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=False),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=False),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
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
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=False),
        )

        # EfficientNet style multi-path
        self.block_0 = Block(16, 16, 1, 1)
        self.block_1 = Block(16, 24, 2, 6)
        self.block_2 = Block(24, 24, 1, 6)
        self.block_3 = Block(24, 32, 2, 6)
        self.block_4 = Block(32, 32, 1, 6)
        self.block_5 = Block(32, 32, 1, 6)
        self.block_6 = Block(32, 48, 2, 6)
        self.block_7 = Block(48, 48, 1, 6)
        self.block_8 = Block(48, 48, 1, 6)
        self.block_9 = Block(48, 48, 1, 6)
        self.block_10 = Block(48, 48, 1, 6)
        self.block_11 = Block(48, 64, 2, 6)
        self.block_12 = Block(64, 64, 1, 6)
        self.block_13 = Block(64, 64, 1, 6)
        self.block_14 = Block(64, 64, 1, 6)
        self.block_15 = Block(64, 64, 1, 6)
        self.block_16 = Block(64, 64, 1, 6)

        # Final feature extractor & global pooling
        self.block_17 = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Conv2d(64, 1280, 1, 1, 0),
            nn.BatchNorm2d(1280),
        )

        # Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1280 * 6 * 6, 384),
            nn.ReLU(inplace=True),
            nn.Linear(384, num_classes),
        )

    def forward(self, x):
        # EfficientNet style feature extraction
        x = self.stem(x)
        x = self.block_0(x)
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.block_3(x)
        x = self.block_4(x)
        x = self.block_5(x)
        x = self.block_6(x)
        x = self.block_7(x)
        x = self.block_8(x)
        x = self.block_9(x)
        x = self.block_10(x)
        x = self.block_11(x)
        x = self.block_12(x)
        x = self.block_13(x)
        x = self.block_14(x)
        x = self.block_15(x)
        x = self.block_16(x)
        x = self.block_17(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()