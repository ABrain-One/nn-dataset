import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = round(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, groups=in_channels),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, groups=1),
            nn.BatchNorm2d(out_channels)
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self._layer = InvertedResidual(32, 32, 1, 2)
        self._layer_1 = InvertedResidual(32, 64, 2, 6)
        self._layer_2 = InvertedResidual(64, 128, 2, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self._layer(x)
        x = self._layer_1(x)
        x = self._layer_2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

# Auto-generated single-schedule CPU model built by PySnake-v1 (133% efficient).
# Primary baseline (depth-wise 3x3, 512->256->128->32) w/ skip (30% 1.0, 23% 2.0, 47% 1.0), 12/24/32/64/80/160/800, 320, 200
# Keep 1.0, down-sample 2.0 at 196,320,320,320,320. 100% 320; 70% 160, 60% 800, 40% 24, 24/160/320; 100% 800.
# 0.87433-1.008% (max 1.1083) | 37.048 | 1.0720138435169832 | 536.780147138454
#     N   K   C  C/G  P  ϵ       G  A    T      C  C/G  C  C/G  C  C/G  C  C/G  C  C/G  C  C/G
# 1111 401  32  32    2     32 32  1.1029 1.0073 1.0073 1.1029 1.1029 1.0073 1.0073 1.1029 1.0073 1.0073 1.1029 1.0073 1.0073 1.0073
# 0111 145  32  32    2     32 32  1.1029 1.1029 1.0073 1.0073 1.0073 1.0073 1.0073 1.1029 1.1029 1.0073 1.1029 1.1029 1.0073 1.0073
# 0001 225  32  32    2     32 32  1.0073 1.1029 1.1029 1.0073 1.0073 1.1029 1.1029 1.0073 1.1029 1.1029 1.1029 1.1029 1.0073 1.0073
# 0000 320  32  32    2     32 32  1.0073 1.0073 1.1029 1.1029 1.1029 1.1029 1.1029 1.0073 1.0073 1.1029 1.1029 1.1029 1.1029 1.1029
# 0000 320  32  32    2     32 32  1.1029 1.1029 1.0073 1.0073 1.0073 1.0073 1.0073 1.1029 1.1029 1.0073 1.1029 1.1029 1.0073 1.0073
# 0011 145  64  64    2     32 64  1.0073 1.0073 1.1029 1.1029 1.1029 1.1029 1.1029 1.0073 1.0073 1.1029 1.1029 1.1029 1.1029 1.1029
# 0011 145  64  64    2     32 64  1.1029 1.1029 1.0073 1.0073 1.