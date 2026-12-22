import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.stride == 1 and x.shape[-1] == x.shape[-2]:
            return x + self.bottleneck(x)
        else:
            return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.dropout = prm.get('dropout', 0.2)
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        # Channel expansion based on in_channels
        channels = [int(self.in_channels * 2 ** i) for i in range(3)]

        # EfficientNet-like block patterns:
        #   [3, 3, 9, 3] for depthwise expansion (efficient_net_b0)
        #   [6, 6, 27, 6] for depthwise expansion (efficient_net_b1)
        #   [9, 9, 45, 9] for depthwise expansion (efficient_net_b2)
        #   [12, 12, 63, 12] for depthwise expansion (efficient_net_b3)
        #   [18, 18, 81, 18] for depthwise expansion (efficient_net_b4)
        #   [24, 24, 99, 24] for depthwise expansion (efficient_net_b5)
        # Note: depthwise expansion can be implemented as a sequence of blocks with the same expansion factor.
        #
        # The following block configuration is an example and might not be optimal.
        # Please design your own EfficientNet-like blocks with the desired depthwise expansion.
        #
        # Use a single convolution to start (e.g., 3x3, 32 channels), then build the block sequence below.
        # Use nn.Sequential() for the entire feature extractor.
        #
        # Block contract:
        # - All blocks must use nn.BatchNorm2d for batchnorm
        # - All blocks must use in_channels, out_channels, and self.dropout (no other args)
        # - All blocks must use stride=1 for the first block in a sequence
        # - All blocks must use stride=2 for the second block in a sequence
        # - All blocks must use stride=2 for the third block in a sequence
        # - All blocks must use stride=2 for the fourth block in a sequence
        # - Use any existing helper blocks (e.g., in utils.py) but do NOT copy the entire block implementation
        # - All blocks must use the given in_channels value for the first block's input channels
        # - Blocks must NOT use any other hyperparams or values (e.g., size, groups, etc.)
        # - All blocks must use out_channels = in_channels * expansion
        # - All blocks must use self.out_channels for the final block's output channels

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU6(inplace=True),
            Block(channels[0], channels[0], stride=1, expansion=4),
            Block(channels[0], channels[0], stride=2, expansion=4),
            Block(channels[0], channels[0], stride=2, expansion=4),
            Block(channels[0], channels[0], stride=2, expansion=4)
        )

        self.blocks = nn.Sequential(
            Block(channels[0], channels[1], stride=2, expansion=4),
            Block(channels[1], channels[1], stride=2, expansion=4),
            Block(channels[1], channels[1], stride=2, expansion=4),
            Block(channels[1], channels[1], stride=2, expansion=4),
            Block(channels[1], channels[2], stride=2, expansion=4),
            Block(channels[2], channels[2], stride=2, expansion=4),
            Block(channels[2], channels[2], stride=2, expansion=4),
            Block(channels[2], channels[2], stride=2, expansion=4)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Linear(channels[2], self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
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