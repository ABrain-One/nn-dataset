import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # Depthwise convolution
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            # Pointwise convolution
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            # Depthwise convolution
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=3, stride=stride, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),

            # Pointwise convolution
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 2),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 2),
            Block(128, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 2),
            Block(256, 256),
            Block(256, 256)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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

class supported_hyperparameters:
    def __init__(self):
        self.hyperparameters = {'lr', 'momentum'}

    def __call__(self, param=None):
        if param:
            return self.hyperparameters[param]
        else:
            return self.hyperparameters

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super(Block, self).__init__()
        self.bottleneck = nn.Sequential(
            # Depthwise convolution
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            # Pointwise convolution
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            # Depthwise convolution
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=3, stride=stride, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),

            # Pointwise convolution
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

# Below 500000 params, edge-efficient 6.20:
# 0.6209705046432667 1100000113026529906680863114620428961141926360663641674312655518695700993203451053019742953423940424931986048348780818929382137739516711872050460931148609715642835224104378860330883354940208138960186831626777171762391804178624256656806801400375459711498043434173257134920834975947725437586789984218724526977181054379948898952241094183870949303059954113339827018198637935793751093138151793980181480771058127326610977827323191152825450341951070173705981793603305816836697654640248137994546600517500275814647967088732007724733476799073523718835400447737470018510485383300897417256734414230223101965744130281925219144016189665931629186136264362917979997073935045295037313754606200400333534584506790493198660861443890052946274