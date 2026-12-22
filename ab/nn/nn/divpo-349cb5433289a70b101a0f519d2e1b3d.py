import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, drop_rate=0.0):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.drop_path = DropPath(drop_prob=drop_rate) if drop_rate > 0.0 else nn.Identity()

        self.conv = nn.Sequential(
            # pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            # depthwise
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            # pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.drop_path(self.conv(x))
        else:
            return self.drop_path(self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            Block(16, 16, 2, expand_ratio=4, drop_rate=0.1),
            Block(16, 32, 2, expand_ratio=4, drop_rate=0.1),
            Block(32, 32, 2, expand_ratio=4, drop_rate=0.1),
            Block(32, 64, 2, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 2, expand_ratio=4, drop_rate=0.1)
        )
        self.blocks = nn.Sequential(
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1),
            Block(64, 64, 1, expand_ratio=4, drop_rate=0.1)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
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

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self) -> str:
        return f'drop_prob={round(self.drop_prob,3):0.3f}'

# helper functions
def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor