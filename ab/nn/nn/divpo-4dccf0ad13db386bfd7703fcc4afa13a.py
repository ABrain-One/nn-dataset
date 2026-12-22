import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.features = nn.Sequential(
            Block(in_channels, 32),
            Block(32, 32, stride=2),
            Block(32, 64),
            Block(64, 64, stride=2),
            Block(64, 128),
            Block(128, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.features(x)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Edge-friendly timm.layers.create_attn (example):
def create_attn(attn_type, attn_dim, attn_heads):
    class Attention(nn.Module):
        def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
            super().__init__()
            self.scale = dim_head ** -0.5
            self.heads = heads
            self.dropout = nn.Dropout(dropout)

            self.attend = nn.Softmax(dim=-1)
            self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
            self.to_out = nn.Linear(dim, dim)

        def forward(self, x):
            b, n, _, h = *x.shape, self.heads
            qkv = self.to_qkv(x).chunk(3, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

            dots = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
            attn = self.attend(dots)
            attn = self.dropout(attn)

            out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
            out = rearrange(out, 'b h n d -> b n (h d)')
            out = self.to_out(out)
            return out

    # attn_type: 'attn', 'attn_softmax', 'attn_scale', 'attn_dropout'
    # attn_dim: 128
    # attn_heads: 2
    if attn_type == 'attn_dropout':
        attn_dropout = prm.get('dropout', 0.0)
        attn = Attention(attn_dim, attn_heads, dropout=attn_dropout)
    else:
        attn = Attention(attn_dim, attn_heads)
    return attn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Pareto-optimal MobileNetV2-style block:
class MobileNetV2Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, attn_heads):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            create_attn('attn', hidden_dim, attn_heads),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )
        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)

class MobileNetV2(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        block = MobileNetV2Block
        layers = []
        out_channels = [16, 24, 32, 64, 96]
        for i, (in_ch, out_ch) in enumerate(zip(out_channels, out_channels[1:])):
            stride = 2 if i == 0 else 1
            attn_heads = 2 if i == 0 else 1
            layers += [
                block(in_ch, out_ch, stride, expand_ratio=2, attn_heads=attn_heads),
                block(out_ch, out_ch, 1, expand_ratio=1, attn_heads=attn_heads)
            ]
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(out_channels[-1], num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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