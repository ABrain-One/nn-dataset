import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=(not use_bn)),
            nn.ReLU(inplace=True),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Block(in_shape[1], 64, use_bn=False),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 256, use_bn=False),
            Block(256, 512, use_bn=False),
            nn.AdaptiveAvgPool2d((4, 4)),
            Block(512, 512)
        )
        self.classifier = nn.Linear(512*4*4, out_shape[0])

        self.momentum = prm.get('momentum', 0.9)
        self.learning_rate = prm.get('lr', 0.02)

    def forward(self, x):
        x = self.blocks(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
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

class DTOperator(nn.Module):
    def __init__(self, dim, r_dim, head_dim=32, group_size=8, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.r_dim = r_dim
        self.head_dim = head_dim
        self.group_size = group_size
        self.eps = eps
        self.q = nn.Parameter(torch.empty(1, self.head_dim, self.group_size, self.group_size))
        self.kv = nn.Parameter(torch.empty(2, self.head_dim, self.group_size, self.group_size))
        self.proj = nn.Parameter(torch.empty(self.dim, self.r_dim))
        self.proj_k = nn.Parameter(torch.empty(self.dim, self.r_dim))
        self.proj_v = nn.Parameter(torch.empty(self.dim, self.r_dim))
        self.proj_r = nn.Parameter(torch.empty(self.dim, self.r_dim))
        self.proj_r_k = nn.Parameter(torch.empty(self.dim, self.r_dim))
        self.proj_r_v = nn.Parameter(torch.empty(self.dim, self.r_dim))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q)
        nn.init.xavier_uniform_(self.kv.view(2, -1))
        nn.init.xavier_uniform_(self.proj)
        nn.init.xavier_uniform_(self.proj_k)
        nn.init.xavier_uniform_(self.proj_v)
        nn.init.xavier_uniform_(self.proj_r)
        nn.init.xavier_uniform_(self.proj_r_k)
        nn.init.xavier_uniform_(self.proj_r_v)

    def forward(self, x, t):
        B, H, W = x.shape[0], x.shape[2], x.shape[3]
        x = rearrange(x, 'b (h w) (c group_size group_size) -> b h w c (group_size group_size)', h=H, w=W, c=self.dim // self.group_size ** 2, group_size=self.group_size)
        r = rearrange(t, 'b (h w) (c group_size group_size) -> b h w c (group_size group_size)', h=H, w=W, c=self.r_dim // self.group_size ** 2, group_size=self.group_size)
        q, k, v = self.q, self.kv[0], self.kv[1]
        r_k, r_v = self.proj_r_k, self.proj_r_v
        q, k, v = map(lambda t: repeat(t, 'b h w c (group_size group_size) -> b h (w c) (group_size group_size)', group_size=self.group_size), (q, k, v))
        r_k, r_v = map(lambda t: repeat(t, 'b h w c (group_size group_size) -> b h (w c) (group_size group_size)', group_size=self.group_size), (r_k, r_v))
        x = einsum('b h (w c) (group_size group_size), b h (w c) (group_size group_size) -> b h w c', x, k) / ((x.norm(dim=-1, keepdim=True) * k.norm(dim=-1, keepdim=True)).clamp(min=self.eps))
        x = x.softmax(dim=-1)
        x = einsum('b h w c, b h (w c) (group_size group_size) -> b h w c', x, v)
        x = rearrange(x, 'b h w c (group_size group_size) -> b (h w) (c group_size group_size)', h=H, w=W, c=self.dim // self.group_size ** 2, group_size=self.group_size)
        r = rearrange(r, 'b h w c (group_size group_size) -> b (h w) (c group_size group_size)', h=H, w=W, c=self.r_dim // self.group_size ** 2, group_size=self.group_size)
        r = einsum('b (h w) (c group_size group_size), b h (w c) (group_size group_size) -> b (h w) c', r, r_k) / ((r.norm(dim=-1, keepdim=True) * r_k.norm(dim=-1, keepdim=True)).clamp(min=self.eps))
        r = r.softmax(dim=-1)
        r = einsum('b (h w) c, b (h w) (w c) (group_size group_size) -> b h w c', r, r_v)
        r = rearrange(r, 'b (h w) (c group_size group_size) -> b h w c (group_size group_size)', h=H, w=W, c=self.r_dim // self.group_size ** 2, group_size=self.group_size)
        x = self.proj(x)
        r = self.proj_r_v(r)
        x = x + r
        return x