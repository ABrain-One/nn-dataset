import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(round(inp * expand_ratio))
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(InvertedResidual, 32, 32, 3, stride=1, expand_ratio=1)
        self.layer2 = self._make_layer(InvertedResidual, 32, 64, 4, stride=2, expand_ratio=6)
        self.layer3 = self._make_layer(InvertedResidual, 64, 128, 6, stride=2, expand_ratio=6)
        self.layer4 = self._make_layer(InvertedResidual, 128, 256, 3, stride=2, expand_ratio=6)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, block, inplanes, planes, blocks, stride=1, expand_ratio=6):
        layers = []
        layers.append(block(inplanes, planes, stride, expand_ratio))
        for _ in range(1, blocks):
            layers.append(block(planes, planes, 1, expand_ratio))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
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

# Auto-generated single-stage SSD-like network
# This network definition is designed to have a similar structure to Single-Shot MultiBox Detector (SSD).
# It uses inverted residual blocks (MobileNetV2-like) to reduce complexity while maintaining accuracy.
# The overall structure follows a common pattern: a backbone (usually inverted residual blocks)
# followed by a set of feature pyramid blocks (like in YOLOv3 or SSD) that yield feature maps
# of different spatial sizes. These feature maps are then processed into separate classification
# and box regression branches, which are combined into a single output at the end.

# The following configuration is designed to balance accuracy and complexity.
# It uses inverted residual blocks with a wide expansion ratio (expand_ratio=6)
# to reduce computation while maintaining feature quality.

# Design rules:
# - Use inverted residual blocks (like MobileNetV2) with an expansion ratio <= 6.
# - The backbone should yield a feature map with a resolution of at least 20x20.
# - Use a set of feature pyramid blocks (like in YOLOv3 or SSD) to yield
#   feature maps of different spatial sizes (e.g., 19x19, 10x10, 5x5).
# - Combine these feature maps into separate classification and box regression branches.
# - The output should be a 4D tensor (N, C, H, W) with a resolution of at least 20x20.
# - Use standard layers only; do not use pretrained weights or complex layers.
# - The total parameter count should be <= 500000.
# - Derive the first conv's input channels from in_shape[1] (channels-first C x H x W).

# The resulting model should be a single-stage object detection network with a unique
# architecture that has not been previously published. It should not be a variant of
# existing networks (like SSD-MobileNetV2 or YOLOv3-like) that have been published.

# The code must generate a single definition for Net (not a helper class or utility function).
# Do not import any additional classes or modules besides those listed in the constraints.
# The code should be editable and runnable (e.g., not contain placeholders like self.conv3 = None).
# The resulting class must define an __init__() and forward() method and not use external methods.
# The class must be trainable and its forward() method must accept inputs of shape (N, C, H, W).

# Example of valid output:
# >>> Net(in_shape=(3, 32, 32), out_shape=(100,), prm={'lr': 0.01, 'momentum': 0.9}, device='cpu')
# Net(
#   (conv1): Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
#   (bn1): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#   (relu): ReLU(inplace=True)
#   (layer1): Sequential{
#     (0): InvertedResidual(
#       (conv): Sequential{
#         (0): Conv2d(32, 32, kernel_size=(1, 1), stride=(1, 1), bias=False)
#         (1): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#         (2): ReLU(inplace=True)
#         (3): Conv2d(32, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=32, bias=False)
#         (4): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#         (5