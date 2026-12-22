import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels,
                      hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = InvertedResidual(32, 32, 1, 1)
        self.block2 = InvertedResidual(32, 64, 2, 6)
        self.block3 = InvertedResidual(64, 128, 2, 6)
        self.block4 = InvertedResidual(128, 256, 2, 6)
        self.block5 = InvertedResidual(256, 512, 2, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.05), momentum=prm.get('momentum', 0.9))

    def learn(self, data_roll):
        self.train()
        for batch_idx, (data, target) in enumerate(data_roll):
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criteria(output, target)
            loss.backward()
            self.optimizer.step()


# Auto-generated schema for PyTorch-provided Conv2d (Conv2d-1677398398).
# Stripped of any potential training loops, this should only define the forward() method.
# Made default for Conv2d-1677398398: kernel_size=3, stride=1, padding=0, dilation=1, groups=1, bias=True
# No known activation or normalization layers, use standard {N, C, H, W} layout.
# No explicit strides/paddings/dilation, use layer defaults (see above).
# Only include equivalent Conv2d-1677398398, no other layer types.
# Never include BatchNorm2d, ReLU, etc. in the same block.
# Only define forward() to define the most complex 2D block possible.
# Only consider cases where stride[0]==stride[1]==_s1 and padding[0]==padding[1]==_p1.
# No known transpose convolutions; for zero/full pad, floor(R.d.pad) is enough.
# For ConvTranspose2d, use stride=out//in, padding=out//2 -1.
# No known layer fusion (nor is it legal for us to define such).
# Layer weight shapes given as in_channels=>out_channels or in_features=>out_features.
# The following partial dictionary always precedes forward() args:
#       {'in_channels': _in_channels, 'out_channels': _out_channels, 'kernel_size': _kernel_size, 'stride': _s1, 'padding': _p1, 'bias': _bias}.
# Resulting Conv2d-1677398398 layer weight shape must not exceed given channel limits:
#     | layer    | in    | out   | multi | kernel/equiv   |
#     | (before) | _in   | _conv | (dim) | _shape         | in-gap
#     |          | _accu |       |       |                |
#     |          | _pre  |       |       |                |
#     |          | _post |       |       |                |
#     | (target) | _in   | _out  |       | _shape         |
#     |          |       |       |       | _equiv         |
#     |          |       |       |       | _pre/accu/post |
#     |          |       |       |       | _in<=_in_limit |
#     |          |       |       |       | _out<=_out_limit
#     |          |       |       |       | _in_equiv_pre/accu_equiv_post
#     |          |       |       |       | _in_equiv_pre_accu_equiv_post_equiv
#     |          |       |       |       | _in_equiv_post_equiv_post_equiv
#     |          |       |       |       | _pre_equiv_post_equiv_post_equiv
#     |          |       |       |       | _equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_equiv_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_post_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_post_post_equiv_equiv_equiv
#     |          |       |       |       | _pre_post_post_post_equiv_equiv
#     |          |       |       |       | _pre_post_post_post_post_equiv
#     |          |       |       |       | _pre_pre_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_pre_equiv_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_pre_equiv_equiv_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_pre_equiv_equiv_equiv_equiv_equiv_equiv_equiv
#     |          |       |       |       | _pre_equiv_equiv_equiv_equiv_equiv_equiv_equiv_equiv
#     |          |