import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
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
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.bottleneck(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Block(3, 16, 2, 4),
            Block(16, 24, 2, 4),
            Block(24, 32, 2, 4),
            Block(32, 64, 2, 4),
            Block(64, 96, 1, 6)
        )
        self.features = nn.Sequential(
            nn.Conv2d(96, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.classifier = nn.Linear(32, out_shape[0])
        self.dropout = nn.Dropout(prm.get('dropout', 0.2))

    def forward(self, x):
        x = self.blocks(x)
        x = self.features(x)
        x = self.dropout(x)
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

class supported_hyperparameters:
    def __init__(self):
        self.hyperparameters = {'lr', 'momentum'}

    def __call__(self, param=None):
        if param:
            return self.hyperparameters[param]
        else:
            return self.hyperparameters

class Block_Layer_Attn(Block):
    def __init__(self, dim, dim_head, num_tokens, dropout):
        self.dim = dim
        self.dim_head = dim_head
        self.num_tokens = num_tokens
        self.dropout = dropout

        inner_dim = dim_head * 2
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(num_tokens, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x):
        b, n, _, h = *x.shape, self.dim_head
        to_k = self.to_k(x)
        to_q = self.to_q(x).transpose(1, 2)
        to_v = self.to_v(x)
        k, q, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (to_k, to_q, to_v))
        k = k.softmax(dim=-2)
        q = q.softmax(dim=-1)
        v = (v * q).softmax(dim=-1)
        v = v.softmax(dim=-2)
        z = (k @ v).diagonal(dim1=-2, dim2=-1)
        x = x + self.to_out(z)
        return x

class Block_Conv(Block):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__(in_channels, out_channels, stride, expansion)
        self.apply_attn = False
        self.dim = 32
        self.dropout = 0.2
        self.tokens = nn.Parameter(torch.randn(3, 1, 1))
        self.attn_mlp = Block_Layer_Attn(dim=32, dim_head=32, num_tokens=self.tokens.shape[1], dropout=self.dropout)

    def _attn_forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.attn_mlp(x)
        x = rearrange(x, 'b h w c -> b c h w')
        return x

    def forward(self, x):
        x = super().forward(x)
        if self.apply_attn:
            x = self._attn_forward(x)
        return x