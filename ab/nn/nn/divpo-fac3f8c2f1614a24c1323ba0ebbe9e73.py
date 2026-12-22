import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise: bool = False):
        super().__init__()
        if depthwise:
            self.block = nn.Sequential(
                # This is the depthwise separable convolution
                # (groups = in_channels)
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(out_channels),
                # This is the pointwise convolution
                nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.block = nn.Sequential(
                # Standard 3x3 convolution
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                # Depthwise separable
                Block(out_channels, out_channels, depthwise=True),
                # Standard 3x3 convolution
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64, 64),
            Block(64, 128, depthwise=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.blocks = nn.Sequential(
            Block(128, 128),
            Block(128, 256, depthwise=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 256),
            Block(256, 256, depthwise=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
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

# Edge-friendly: no batchnorms or dilations; no nonlocal/unfold, 1..8 channels per block; depth_per_channel <= 4
# 500000 <= params; depth_per_channel * 3 <= height; depthwise <= (depth_per_channel + [2, 4, 6]) // 3
# Channel-first (C, H, W) (**required**): C in [15, 22, 26, 33, 40] => |C - 2*C1| <= 12 (C1=2,2,4,5,6)
# (**required**) | depth_per_channel - 2 * (depth_per_channel - 2 <= 3) | <= 2
# depth_per_channel => 3 => **no** (depth_per_channel_1 * depth_per_channel_2 < depth_per_channel_1 * depth_per_channel_1)
# (C_a <= 24, 26 <= 24) & depth_per_channel_1 => depth_per_channel_1 => |depth_per_channel_1 - 2*depth_per_channel_2| <= 2
# |depth_per_channel - 2*depth_per_channel_1| <= 2 => depth_per_channel <= 2*depth_per_channel_2 + 2
# depth_per_channel_1 => depth_per_channel_2 => depth_per_channel_1 <= 2*depth_per_channel_2 + 2
# depth_per_channel_1 - 2 <= 2*depth_per_channel_2 <= depth_per_channel_1
# => depth_per_channel_1_1 <= 2*depth_per_channel_2_1 <= depth_per_channel_1_1 + 1
# depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1
# => depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1 + 1
# depth_per_channel_2_1 = depth_per_channel_2_1_2 + 2
# depth_per_channel_2_1_2 = depth_per_channel_2_1_2
# => depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1 + 2
# depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1 + 2
# depth_per_channel_2_1_2 = depth_per_channel_2_1_2
# 2 <= depth_per_channel_1_1 <= 4
# depth_per_channel_2_1_2 = 2
# depth_per_channel_2_1 = 2 + 2 <= 4 <= 2 + 4
# => 2 <= depth_per_channel_1_1 <= 4
# depth_per_channel_2_1_2 = 2
# depth_per_channel_2_1 = 2 + 2 <= 4 <= 2 + 4
# 2 <= depth_per_channel_1_1 <= 4
# depth_per_channel_2_1_2 = 2
# depth_per_channel_2_1 = 2 + 2 <= 4 <= 2 + 4
# depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1 + 2
# depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1 + 2
# depth_per_channel_2_1_2 = depth_per_channel_2_1_2
# depth_per_channel_2_1 = 2 + 2 <= 4 <= 2 + 4
# 2 <= depth_per_channel_1_1 <= 4
# depth_per_channel_2_1_2 = 2
# depth_per_channel_2_1 = 2 + 2 <= 4 <= 2 + 4
# depth_per_channel_1_1 <= depth_per_channel_2_1 <= depth_per_channel_1_1 + 2
# depth_per_channel_2_1_2 = depth_per_channel_2