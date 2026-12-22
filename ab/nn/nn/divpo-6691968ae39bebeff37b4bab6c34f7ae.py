import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """Depthwise separable block.

    Attributes:
        depthwise (nn.Conv2d): A depthwise convolution layer.
        pointwise (nn.Conv2d): A pointwise convolution layer.
        relu (nn.ReLU): An activation function.
    """
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        """
        Initializes a DepthwiseSeparable block.

        Args:
            in_channels (int): The number of input channels.
            out_channels (int): The number of output channels.
            stride (int): The stride for the convolution.
            expand_ratio (float): The expand ratio for the block.
        """
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels

        hidden_channels = int(in_channels * expand_ratio)
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU()
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.SiLU()

    def forward(self, x):
        """
        Defines the forward pass of the block.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (B, C, H, W).
        """
        out = self.depthwise(x)
        out = self.pointwise(out)
        if self.use_res_connect:
            out = out + x
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            Block(32, 32, stride=1, expand_ratio=1),
            Block(32, 64, stride=2, expand_ratio=4),
            Block(64, 64, stride=1, expand_ratio=4),
            Block(64, 128, stride=2, expand_ratio=4),
            Block(128, 128, stride=1, expand_ratio=4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = x.view(x.size(0), -1)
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

    def __repr__(self):
        return f'MobileNetv2(in_channels={self.in_channels}, num_classes={self.num_classes})'

class SiLU(nn.Module):
    def __init__(self):
        super(SiLU, self).__init__()

    def forward(self, input):
        return torch.nn.functional.silu(input)

def supported_hyperparameters():
    return {'lr', 'momentum'}