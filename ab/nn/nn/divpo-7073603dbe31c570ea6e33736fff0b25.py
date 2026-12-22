import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, n=3, 32-128
            # e.g. nn.Sequential(
            #     InvertedResidual(32, 32, 3, 1, 1, 1, 1),
            #     InvertedResidual(32, 32, 3, 1, 3, 2, 2),
            #     InvertedResidual(32, 64, 3, 2, 3, 2, 3)
            # )
            # ... repeat blocks as needed for param count ...
            # Final adaptive average pooling and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 500),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(500, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, input_dim, output_dim):
        super().__init__()
        self.same_padding = (kernel_size - 1) // 2
        self.idconv1 = (stride == 1 and in_channels == out_channels)
        self.idconv2 = (expand_ratio == 1 and in_channels == out_channels)
        conv = (
            nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size, stride, self.same_padding, groups=in_channels, bias=False)
            if expand_ratio != 1 else nn.Identity()
        )
        bn = nn.BatchNorm2d(in_channels * expand_ratio)
        act = nn.ReLU(inplace=True)
        # pointwise
        self.conv = nn.Sequential(
            conv,
            bn,
            act
        )
        # depthwise
        self.dwconv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size, stride, self.same_padding, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            act
        )
        # pointwise
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.conv(x)
        out = self.dwconv(out)
        out = self.conv2(out)
        return out + x if self.idconv1 else out