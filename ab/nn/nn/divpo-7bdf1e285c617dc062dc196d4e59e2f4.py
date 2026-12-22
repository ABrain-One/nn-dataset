import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=1
            # e.g. InvertedResidual(32, 32, 1, 1, 16, 1)
            # ... replace with your own block design ...
            # Final projection
            nn.AdaptiveAvgPool2d((64, 64)),
            nn.Flatten(),
            nn.Linear(32 * 64 * 64, 512),
            nn.ReLU(inplace=True),
            # Dropout (if prm['dropout'] > 0)
            # Weight decay (if prm['weight_decay'] > 0)
            nn.Linear(512, num_classes)
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.to(device)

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
            weight_decay=prm.get('weight_decay', 0.0005)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# Example inverted residual block (for structure reference, NOT part of the final submission):
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3, padding=1):
        super().__init__()
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self._expand_conv = None
        self._depthwise_conv = None
        self._project_conv = None
        self.conv = None
        self._build_conv_block(in_channels, out_channels, expand_ratio, kernel_size, padding)

    def _build_conv_block(self, in_channels, out_channels, expand_ratio, kernel_size, padding):
        hidden_channels = int(in_channels * expand_ratio)
        self._expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True)
        )
        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=kernel_size, stride=self.stride, padding=padding, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True)
        )
        self._project_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def _make_divisible(self, v, divisor=8, min_value=None):
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        # Make sure that round down does not go down by more than 10%.
        if new_v < v:
            new_v += divisor
        return new_v

    def _round_channels(self, ch):
        return self._make_divisible(ch)

    def _swish(self, x):
        return x * torch.sigmoid(x)

    def _apply_kernel_size(self, x):
        return self._depthwise_conv(self._expand_conv(x))

    def _apply_se(self, x, se):
        se = se.view(se.size(0), se.size(1), 1, 1)
        return x * se

    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            self._expand_conv,
            self._depthwise_conv,
            self._project_conv
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.expand_ratio = expand_ratio
        self.kernel_size = kernel_size
        self.padding = padding

        self.apply(self._inverted_residual_weight_init)

    def _inverted_residual_weight_init(self, m):
        if isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()