import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res = stride == 1 and in_channels == out_channels

        self.block = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride=stride, padding=dilation, groups=hidden_dim, bias=False, dilation=dilation),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res:
            return x + self.block(x)
        else:
            return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            Block(in_channels, 32, expand_ratio=1, dilation=1),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 128, expand_ratio=1, dilation=2),
            Block(128, 256, stride=2),
            Block(256, 256, expand_ratio=1, dilation=2)
        )
        self.block1 = nn.Sequential(
            Block(256, 256, expand_ratio=4, dilation=2),
            Block(256, 256, expand_ratio=4, dilation=2),
            Block(256, 256, expand_ratio=4, dilation=2)
        )
        self.block2 = nn.Sequential(
            Block(256, 384, stride=2, dilation=2),
            Block(384, 384, expand_ratio=4, dilation=2),
            Block(384, 384, expand_ratio=4, dilation=2)
        )
        self.block3 = nn.Sequential(
            Block(384, 512, stride=2, dilation=2),
            Block(512, 512, expand_ratio=4, dilation=2),
            Block(512, 512, expand_ratio=4, dilation=2)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        self._initialize_weights()

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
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