import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.expand_conv = nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels * expansion)
        self.act = nn.ReLU(inplace=True)
        self.depthwise_conv = nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False)
        self.bn2 = nn.BatchNorm2d(in_channels * expansion)
        self.squeeze_conv = nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x
        out = self.expand_conv(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.depthwise_conv(out)
        out = self.bn2(out)
        out = self.act(out)
        out = self.squeeze_conv(out)
        out = self.bn3(out)

        if out.shape == identity.shape:
            out += identity
        return out

    def fuse_conv_bn(self, conv, bn):
        # https://tehnokv.com/posts/fusing-batchnorm-and-conv/
        w = conv.weight.clone().requires_grad_(False)
        if conv.groups != 1:
            raise ValueError("Cannot fuse group convs")

        # Note: Batchnorm's weight is always gamma.
        assert bn.weight.shape == (conv.out_channels, )

        bn_mean = bn.running_mean
        bn_variance = bn.running_var
        bn_std = torch.sqrt(bn_variance + bn.eps)
        scale = bn.weight / bn_std
        zero_point = bn.bias - bn_mean * scale

        # scale & zero_point are C-wise
        # (C, 1, 1)
        w.mul_(scale.view(w.shape[0], 1, 1, 1))
        w.add_(zero_point.view(w.shape[0], 1, 1, 1))

        return nn.Conv2d(
            in_channels=w.shape[1],
            out_channels=w.shape[0],
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        ).to(w.device).requires_grad_(False).from_numpy(w.cpu().numpy())

    def fuse(self):
        fused_conv = self.fuse_conv_bn(self.expand_conv, self.bn1)
        fused_conv = self.fuse_conv_bn(fused_conv, self.bn2)
        fused_conv = self.fuse_conv_bn(fused_conv, self.bn3)
        self.squeeze_conv = fused_conv
        self.expand_conv = self.bn1 = self.bn2 = self.bn3 = None


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 16, 2),
            Block(16, 24, 2),
            Block(24, 40, 2),
            Block(40, 80, 2),
            Block(80, 96, 1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(96, num_classes)
        self.apply(self._init_weights)

        # Edge-friendly training parameters
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, Block):
            m.squeeze_conv.weight.data.normal_(0, 0.01)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criterion = nn.CrossEntropyLoss()
        self.to(self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def supported_hyperparameters(self):
        return ['lr', 'momentum']