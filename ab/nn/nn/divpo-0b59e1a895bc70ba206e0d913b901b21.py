import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3, dilation=1):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        self.expand_channels = expand_ratio * in_channels
        self.pointwise_conv1 = nn.Conv2d(
            in_channels,
            self.expand_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        )
        self.depthwise_conv = nn.Conv2d(
            self.expand_channels,
            self.expand_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            groups=self.expand_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(self.expand_channels)
        self.relu = nn.ReLU6(inplace=True)
        self.pointwise_conv2 = nn.Conv2d(
            self.expand_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        if self.use_res_connect:
            residual = x
        out = self.pointwise_conv1(x)
        out = self.depthwise_conv(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.pointwise_conv2(out)
        out = self.bn2(out)
        if self.use_res_connect:
            out = out + residual
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.patch_embed = nn.Conv2d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.blocks = nn.Sequential(
            Block(64, 64, expand_ratio=2),
            Block(64, 64, expand_ratio=2),
            Block(64, 64, expand_ratio=2),
            Block(64, 64, expand_ratio=2),
            Block(64, 64, expand_ratio=2)
        )
        self.linear_proj = nn.Linear(64, num_classes)
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.blocks(x)
        B, C, H, W = x.shape
        x = x.reshape(B, C, -1).mean(dim=-1)
        x = self.linear_proj(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
        self.criterion = torch.nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
            self.optimizer.step()