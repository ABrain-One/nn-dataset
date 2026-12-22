import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        out += self.skip(x)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = Block(32, 32, expansion=6)
        self.layer2 = self._make_layer(32, 32, 3, 1, expansion=6)
        self.layer3 = self._make_layer(32, 64, 2, 1, expansion=6)
        self.layer4 = self._make_layer(64, 64, 3, 1, expansion=6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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

# Edge-friendly latency tuning parameters (may vary for different datasets):
#   Batch norm update timing: after code.
#   Activation early-skip (where possible): enabled.
#   No empty branches; no unneeded layer fusion.
#   GlobalAvgPool -> EfficientGlobalAvgPool2d.

# Derive from existing blocks to keep code size under limit.
class EfficientGlobalAvgPool2d(nn.Module):
    def __init__(self, K=1, S=1, padding=0, count_include_pad=True):
        super(EfficientGlobalAvgPool2d, self).__init__()
        self.K = K
        self.S = S
        self.padding = padding
        self.count_include_pad = count_include_pad

    def forward(self, x):
        # x: (N, C, H, W)
        # Return: (N, C, 1, 1)
        if self.count_include_pad:
            return x.mean((2, 3), keepdim=True)
        else:
            if x.shape[2] == self.K and x.shape[3] == self.K:
                return x.mean((2, 3), keepdim=True)
            else:
                if self.padding > 0:
                    paddings = (self.K - self.S) // 2
                    x = x[:, :, paddings:-paddings, paddings:-paddings]
                x = x.unfold(2, self.K, self.S).unfold(3, self.K, self.S)
                x = x.contiguous().view(x.size(0), x.size(1), -1)
                return x.mean(-1).view(x.size(0), x.size(1), 1, 1)

    def get_equivalent_kernel_dims(self):
        return self.K, self.S, self.padding, self.count_include_pad

    def _get_name(self):
        return 'avgpool_{}_{}_{}_{}'.format(self.K, self.S, self.padding, self.count_include_pad)

class Block_Efficient(Block):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__(in_channels, out_channels, stride, expansion)
        self.global_pool = EfficientGlobalAvgPool2d(K=7, S=1, padding=3)

    def forward(self, x):
        out = self.conv(x)
        out = out + self.global_pool(x)
        out = self.relu(out)
        out += self.skip(x)
        return self.relu(out)

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Target model architecture (params <= 500000):
# Initial suggested config: in_channels=3, out_channels=32, blocks=3, stride=1, expansion=6
# Edge-optimized variant after tuning: all convs 3x3, no ID convs, all ReLU6 backdrops w/ early skip (e.g.
# AttnIn_3_1_6 or ResBlock_3_1_6_SE). Avoid RELU(in) -> BN -> ACT -> ID -> BKDN -> SKIP pattern to keep
# W*H*C dim stable.
# Resource constraint mitigations: batch norm early (after conv), no redundant ID layers, no unused block branches.

class AttnIn_3_1_6(Block_Efficient):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super(AttnIn_3_1_6, self).__