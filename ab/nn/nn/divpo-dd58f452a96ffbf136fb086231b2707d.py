import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1, groups=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, dilation, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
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
            Block(in_channels, 32, expand_ratio=1),
            Block(32, 32, expand_ratio=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, expand_ratio=3),
            Block(64, 64, expand_ratio=3),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64, 128, expand_ratio=4),
            Block(128, 128, expand_ratio=4),
            Block(128, 128, expand_ratio=4)
        )
        self.blocks = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256, expand_ratio=6),
            Block(256, 256, expand_ratio=6),
            Block(256, 256, expand_ratio=6),
            Block(256, 256, expand_ratio=6),
            Block(256, 256, expand_ratio=6),
            Block(256, 256, stride=2),
            Block(256, 512, expand_ratio=6),
            Block(512, 512, expand_ratio=6),
            Block(512, 512, expand_ratio=6),
            Block(512, 512, expand_ratio=6),
            Block(512, 512, expand_ratio=6),
            Block(512, 512, stride=2),
            Block(512, 768, expand_ratio=6),
            Block(768, 768, expand_ratio=6),
            Block(768, 768, expand_ratio=6)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(768, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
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
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1, groups=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, dilation, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Required function to generate the architecture
def make_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    return Net(in_shape, out_shape, prm, device)