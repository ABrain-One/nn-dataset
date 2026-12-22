import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Implement the following block
class Block(nn.Module):
    # Replace this with a block inspired by the following patterns:
    # * Attention: attention(x.mean(1, keepdim=True) + x.mean(2, keepdim=True))
    # * Residual: x + self.res(x)
    # * ResidualBlock: block + nn.Sequential(block, channel_attn(block), block)
    # Target TPS and sparsity for minimal architecture
    def __init__(self, in_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x):
        return x + self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        drop_rate = prm.get('dropout', 0.0)
        kernel_sizes = [3, 3, 3, 3, 3, 3, 3, 3]
        dilations = [1, 2, 3, 5, 7, 1, 2, 3]
        num_blocks = 1
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32),
            nn.Dropout(p=drop_rate),
            *self.make_blocks(32, 32, 2, num_blocks, drop_rate),
            Block(32),
            nn.Dropout(p=drop_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
            *self.make_blocks(32, 64, 2, num_blocks, drop_rate),
            Block(64),
            nn.Dropout(p=drop_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
            *self.make_blocks(64, 128, 2, num_blocks, drop_rate),
            Block(128),
            nn.Dropout(p=drop_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
            *self.make_blocks(128, 256, 2, num_blocks, drop_rate),
            Block(256),
            nn.Dropout(p=drop_rate),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(6 * 6 * 256, num_classes)
        )

    def make_blocks(self, in_channels, out_channels, groups, num_blocks, drop_rate):
        blocks = []
        for _ in range(num_blocks):
            blocks.append(nn.Sequential(
                *self.make_block(in_channels, out_channels, groups, drop_rate)
            ))
            in_channels = out_channels
        return blocks

    def make_block(self, in_channels, out_channels, groups, drop_rate):
        return [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout(drop_rate),
            Block(out_channels)
        ]

    def forward(self, x):
        x = self.stem(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
        )

    def learn(self, data_roll):
        self.train()
        for batch_idx, (data, target) in enumerate(data_roll):
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criteria(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()