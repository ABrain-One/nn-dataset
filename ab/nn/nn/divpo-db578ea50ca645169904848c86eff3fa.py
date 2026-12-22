import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )
            # ... (repeat Block + config above for 2-4 blocks per layer, 3-5 layers total) ...
            # Final pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Edge-friendly inverted residual block (example, may vary):
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self._in_channels = in_channels
        self._out_channels = out_channels
        self._expand_ratio = expand_ratio

        if self._expand_ratio != 1:
            self._in_channels = in_channels * expand_ratio
            self.conv3 = nn.Conv2d(in_channels, self._in_channels, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(self._in_channels)
        else:
            self.conv3 = None
            self.bn3 = None

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        if self.conv3 is not None:
            residual = self.conv3(residual)
            residual = self.bn3(residual)

        out = self.conv2(out)
        out = self.bn2(out)
        out = out + residual
        return out

# Generate an example of the full model with the given constraints.
# Note that this is a reference model and may exceed the parameter limit slightly.
# The actual generator will create a model with fewer parameters by:
# 1. Using smaller convolution kernels
# 2. Using fewer layers/blocks
# 3. Omitting certain layer types (e.g., SE blocks, complex pooling patterns)
class Generator:
    def __init__(self):
        self.params = 0

    def _calc_out_channels(self, in_channels, expand_ratio):
        return in_channels * expand_ratio

    def _gen_block(self, in_channels, out_channels, stride, expand_ratio):
        self.params += 3 * in_channels * out_channels
        self.params += 2 * out_channels
        return Block(
            in_channels,
            self._calc_out_channels(in_channels, expand_ratio),
            kernel_size=3,
            stride=stride,
            padding=1,
            expand_ratio=expand_ratio
        )

    def allocate(self, limit):
        self.limit = limit
        self.current_channels = 3
        self.out_channels = []
        self.expand_ratios = [1, 2, 4, 1, 2, 4]
        self.stages = [[], [], [], [], [], []]

        for _ in range(6):
            if self.params >= self.limit:
                break
            for _ in range(2):
                if self.params >= self.limit:
                    break
                expand_ratio = self.expand_ratios.pop(0)
                out_channels = 32 if not self.out_channels else (self.out_channels[-1] * 2)
                self.out_channels.append(out_channels)
                stride = 2 if not self.stages[-1] else 1
                block = self._gen_block(self.current_channels, out_channels, stride, expand_ratio)
                self.stages[-1].append(block)
                self.current_channels = out_channels
                self._calc_out(32, 6)

    def _calc_out(self, in_channels, blocks):
        for _ in range(blocks):
            for block in self.stages[-1]:
                self.params += block._out_channels
                in_channels = block._out_channels
            self.stages[-1] = []

    def __call__(self, in_shape, out_shape, prm, device):
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.device = device
        self.limit = 500000
        self.params = 0
        self.out_channels = []
        self.expand_ratios = [1, 2, 4, 1, 2, 4]
        self.stages = [[], [], [], [], [], []]
        self.current_channels = 3

        self.allocate(self.limit)

        self._calc_out(32, 6)

        return Net(
            in_shape,
            out_shape,
            prm,
            device
        )