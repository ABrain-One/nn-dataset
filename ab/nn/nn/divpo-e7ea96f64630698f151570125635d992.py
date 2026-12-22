import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# This is the first time we're seeing the Block class. It's a simple combination of a 2D
# convolution, batch normalization, and a ReLU activation. No surprises here!
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

# This is our new focus: EfficientStem. Its job is to take an input of shape
# [batch, channels, height, width] and output a feature map of shape [batch, out_channels, 8, 8].
# There are no given dimensions to use for height or width, so you'll need to figure
# out how to reduce the input as much as possible before reaching the output size.
# This is where you'll have to do some math!
#
# You must use standard layers only. No pretrained weights, no custom activation,
# no custom resnext/resnet blocks, no pooling besides MaxPool2d, no attention.
class EfficientStem(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Note: in_shape is in the format (channels, height, width)
        self.blocks = nn.Sequential(
            Block(in_channels, out_channels // 2),
            Block(out_channels // 2, out_channels // 2),
            Block(out_channels // 2, out_channels),
            Block(out_channels, out_channels),
            Block(out_channels, out_channels),
            Block(out_channels, out_channels),
            Block(out_channels, out_channels)
        )

    def forward(self, x):
        # x.shape = [batch, in_channels, height, width]
        x = self.blocks(x)
        return x


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = EfficientStem(in_channels, 32)
        self.block1 = Block(32, 32)
        self.block2 = Block(32, 64)

        self.pool = nn.MaxPool2d(2, 2)

        self.block3 = Block(64, 128)
        self.block4 = Block(128, 128)

        self.block5 = Block(128, 256)
        self.block6 = Block(256, 256)

        self.block7 = Block(256, 512)
        self.block8 = Block(512, 512)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)

        x = self.block1(x)
        x = self.pool(x)

        x = self.block2(x)
        x = self.pool(x)

        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)

        x = self.block5(x)
        x = self.block6(x)
        x = self.pool(x)

        x = self.block7(x)
        x = self.block8(x)
        x = self.avgpool(x)
        x = x.flatten(1)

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