import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, expand_ratio=3),
            nn.MaxPool2d(2, 2),
            Block(64, 128, expand_ratio=3),
        )
        self.blocks = nn.Sequential(Block(128, 128), Block(128, 128), Block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, num_classes))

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

class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        x = x.view(-1, x.shape[-1])
        return self.proj(x)

class _PixelMixer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = _Block(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, -1)
        x = torch.nn.functional.unfold(x, kernel_size=(H, W), stride=1).transpose(1, 2).contiguous()
        x = self.block(x)
        x = x.view(B, x.shape[1], H, W)
        return x

class _PerformerMLP(nn.Module):
    def __init__(self, dim, heads, max_freq=16):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.max_freq = max_freq
        self.scale = torch.log(torch.tensor(max_freq))
        self.emb = nn.Embedding(max_freq, dim // heads)
        self.proj = nn.Linear(dim // heads, dim)

    def forward(self, x, freq=None):
        B, C, H, W = x.shape
        if freq is None:
            freq = torch.arange(self.max_freq, device=x.device)
            freq = (freq / self.max_freq) * self.scale
        freq = freq.view(1, -1, 1, 1)
        freq = freq.expand(B, -1, H, W)
        freq = self.emb(freq)
        freq = freq.view(B, freq.shape[1], H * W).transpose(1, 2)
        x = x.view(B, C, H * W)
        x = torch.einsum("bcd,df->bce", x, freq)
        x = x.view(B, self.heads * H, self.dim // self.heads, W)
        x = x.permute(0, 2, 1, 3)
        x = torch.nn.functional.unfold(x, kernel_size=(H, 1), stride=1).transpose(1, 2).contiguous()
        x = self.proj(x)
        return x

class AttentionHead(nn.Module):
    def __init__(self, dim, dim_head, num_patches, local_window_size):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head
        self.local_window_size = local_window_size
        self.proj = nn.Linear(num_patches, dim_head * num_patches)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, -1)
        freq = torch.arange(H, device=x.device)
        freq = torch.nn.functional.interpolate(freq.view(1, 1, H, 1), size=(H, W), mode='bicubic', align_corners=False).view(H, W)
        freq = torch.nn.functional.unfold(freq, kernel_size=(self.local_window_size, 1), stride=1).transpose(1, 2).contiguous()
        x = torch.nn.functional.unfold(x, kernel_size=(H, 1), stride=1).transpose(1, 2).contiguous()
        x = torch.einsum("bcd,df->bce", x, freq)
        x = x.view(B, C, -1)
        x = self.proj(x)
        return x * self.scale

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, head_dim=64, local_window_size=7):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.dim_head = dim // num_heads
        self.local_window_size = local_window_size
        self.heads = nn.ModuleList(AttentionHead(dim, self.dim_head, num_heads, local_window_size) for _ in range(num_heads))
        self.proj = nn.Linear(num_heads * self.dim_head, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = torch.nn.functional.unfold(x, kernel_size=(H, 1), stride=1).transpose(1, 2).contiguous