import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # In the following blocks, follow the structure:
            # Block(in_channels, out_channels, kernel_size, stride, expand_ratio),
            # with your own choice of:
            # - out_channels (e.g., 32, 64, 128)
            # - kernel_size (e.g., 3, 5)
            # - stride (e.g., 1, 2)
            # - expand_ratio (e.g., 1, 2, 4)
            Block(32, 64, 3, 1, 2),
            Block(64, 128, 3, 2, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.layers(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self._expand_conv = None
        self._depthwise_conv = None
        self._project_conv = None
        inp = in_channels * expand_ratio
        self._expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, inp, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inp),
            nn.ReLU6(inplace=True),
        ) if expand_ratio != 1 else nn.Sequential()
        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(inp, inp, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=inp, bias=False),
            nn.BatchNorm2d(inp),
            nn.ReLU6(inplace=True),
        )
        self._project_conv = nn.Sequential(
            nn.Conv2d(inp, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if expand_ratio != 1 else nn.Sequential()

    def forward(self, x):
        if self.use_res_connect:
            return x + self._depthwise_conv(self._expand_conv(x))
        return self._project_conv(self._depthwise_conv(self._expand_conv(x)))