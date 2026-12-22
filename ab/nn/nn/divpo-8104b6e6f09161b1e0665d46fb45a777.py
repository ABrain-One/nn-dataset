import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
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
        in_channels = in_shape[1]  # should be 3 for RGB input
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 64, 2, 4),
            InvertedResidual(64, 128, 2, 4),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __getstate__(self):
        d = super().__getstate__()
        try:
            d['_InvertedResidual__select_depthwise'] = False
        except:
            pass
        return d

    def __setstate__(self, state):
        super().__setstate__(state)
        try:
            self._InvertedResidual__select_depthwise = not hasattr(
                InvertedResidual, 'depthwise'
            )
        except:
            pass
    base = InvertedResidual
    class _Gelu(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = torch.nn.Parameter(torch.tensor([1.702])).requires_grad_(False)
        def forward(self, x):
            return 0.5 * x * (1 + torch.tanh(self.alpha * (2 / np.pi).sqrt() * (x + 0.044715 * x.pow(3))))
    class _SelectAdaptivePool(nn.Module):
        def __init__(self, t, output_size=None):
            super().__init__()
            self.output_size = output_size
            self.pool = {
                'avg': nn.AdaptiveAvgPool2d,
                'max': nn.AdaptiveMaxPool2d,
                'attn': nn.AdaptiveAvgPool2d,
            }[t]
        def forward(self, x):
            if self.output_size:
                x = self.pool(self.output_size)(x)
            else:
                x = self.pool((x.shape[-2:]))(x)
            return x
    class _Attn(nn.Module):
        def __init__(self, c1, c2, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
            super().__init__()
            self.num_heads = num_heads
            self.c = c1 // num_heads
            self.wq = nn.Linear(c1, c1, bias=qkv_bias)
            self.wk = nn.Linear(c1, c1, bias=qkv_bias)
            self.wv = nn.Linear(c1, c1, bias=qkv_bias)
            self.w0 = nn.Linear(c1, c2)
            self.dp = nn.Dropout(attn_drop)
            self.dq = nn.Dropout(proj_drop)
            self.dd = nn.Dropout(proj_drop)
            self.dv = nn.Dropout(proj_drop)
            self.norm = nn.LayerNorm(c1)
            self.pool = _SelectAdaptivePool('attn')
        def forward(self, x):
            b, n, c = x.shape
            q = self.wq(x).view(b, n, self.num_heads, self.c)
            k = self.wk(x).view(b, n, self.num_heads, self.c)
            v = self.wv(x).view(b, n, self.num_heads, self.c)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn = (q @ k.transpose(-2, -1)) * (c ** -0.5)
            attn = attn.softmax(dim=-1)
            attn = self.dp(attn)
            x = (attn @ v).transpose(1, 2).flatten(2)
            x = self.norm(x)
            x = self.w0(x)
            x = self.dq(x)
            x = self.dd(x)
            x = self.dv(x)
            x = self.pool(x)
            return x
    class _ConvNextBlock(nn.Module):
        def __init__(self, in_channels, out_channels, stride=1, drop_path=0.):
            super().__init__()
            self.dwconv = nn.Conv2d(in_channels, in_channels, kernel_size=7, stride=stride, padding=3, groups=in_channels)
            self.norm = nn.BatchNorm2d(in_channels)
            self.gelu = _Gelu()
            self.pwconv1 = nn.Linear(in_channels, out_channels)
            self.drop_path = nn.Identity()
            self.pwconv2 = nn.Linear(out_channels, out_channels)
            self.drop_path = nn.Identity()
            self.proj = nn.Linear(out_channels, out_channels)
            self.drop_path = nn.Identity()
            self.drop_path = nn.Identity()