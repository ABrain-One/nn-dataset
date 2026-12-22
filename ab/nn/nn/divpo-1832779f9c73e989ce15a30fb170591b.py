import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=in_channels),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV3(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            InvertedResidual(16, 16, 1, 3),
            InvertedResidual(16, 24, 2, 3),
            InvertedResidual(24, 24, 1, 3),
            InvertedResidual(24, 32, 2, 3),
            InvertedResidual(32, 32, 1, 3),
            InvertedResidual(32, 64, 2, 3),
            InvertedResidual(64, 64, 1, 3),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Edge-friendly latency target (for example, 75% of fast-runtime InvertedResidual)
# Typical layer timings: Conv2d (7.6ms), InvertedResidual (3.8ms), F.max_pool2d (2.0ms),
#                        nn.BatchNorm2d (1.2ms), ReLU (0.9ms)
# This is a rough estimate, optimal layer-sizes depend on the overall layer count

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.mobilenetv3 = MobileNetV3(32, num_classes)
        self.classifier = nn.Linear(num_classes, num_classes)

        layer_specs = [
            # (name, channels, kernel_size, stride, padding)
            # Example: ('conv1', 32, 3, 1, 1),
        ]
        for name, channels, kernel_size, stride, padding in layer_specs:
            setattr(self, name, nn.Conv2d(channels, channels, kernel_size, stride, padding, bias=False))

        self.embed = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self._is_training = None

        def init_(m):
            if type(m) == nn.Conv2d:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(init_)

    def forward(self, x):
        x = self.features(x)
        x = self.mobilenetv3(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.loss_fn = nn.CrossEntropyLoss()
        self._is_training = True

    def learn(self, train_data):
        if not self._is_training:
            self.train()

        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.loss_fn(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()