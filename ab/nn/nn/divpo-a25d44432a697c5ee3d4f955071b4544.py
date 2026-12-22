import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride, 1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2),
            Block(32, 32, 1, 6),
            Block(32, 32, 1, 6),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            Block(64, 64, 2),
            Block(64, 64, 1, 6),
            Block(64, 64, 1, 6),
            Block(64, 64, 1, 6),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            Block(128, 128, 2),
            Block(128, 128, 1, 6),
            Block(128, 128, 1, 6)
        )

        self.layer1 = Block(128, 256, 2, 6)
        self.layer2 = nn.Sequential(
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6),
            Block(256, 256, 1, 6)
        )

        self.layer3 = nn.Sequential(
            Block(256, 512, 2, 6),
            Block(512, 512, 1, 6),
            Block(512, 512, 1, 6),
            Block(512, 512, 1, 6),
            Block(512, 512, 1, 6)
        )

        self.layer4 = nn.Sequential(
            Block(512, 1024, 2, 6),
            Block(1024, 1024, 1, 6)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)

        x = self.avgpool(x)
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

    # Edge-friendly latency tuning suggestions (given the block design):
    # - Use groups in convolutions to divide the computational load across parallel execution units.
    # - Use bottleneck or residual blocks to reduce the number of operations per layer.
    # - Optimize for the target hardware's CPU architecture (e.g. ARM, x86_64).
    # - Choose kernel sizes and strides that achieve the same level of downsampling with the least number of layers.
    # - Quantize the model to int8 operations if supported by the hardware.
    # - Use in-place operations and avoid unnecessary casts and memory copies.
    # - Experiment with different activation functions for better early-layer convergence and steady-state error.
    # - If adding dropout: max_dropout_ratio = 0.5, dropout_step = (1 - max_dropout_ratio) / (num_layers - 1).
    # - The given block already has some tuning for edge-performance (expansion and repeat count).
    # - Ensure the whole net stays below the param limit. If favorites among blocks change the stride, check overall stride is 1.