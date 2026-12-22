import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = round(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive input channels
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.Conv2d(64, 72, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(72),
            nn.ReLU6(inplace=True),
            nn.Conv2d(72, 72, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(72),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(in_channels=72, out_channels=18, stride=1, expand_ratio=6),
            nn.Conv2d(18, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self._dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self._dropout(x)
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

# This is the expected behavior of the utility function after a successful export.
# This script should be compatible with Python 3.8+ and PyTorch 1.8.1+
# Checkpoint size must be below 200000.00 MB (limit is 200000.00 MB).
# It should produce a single .pkl file for NetModule (not .py/.txt files).
# The .pkl file should contain a single object under the key "model_module".
# The .pkl file should be < 200000.00 MB in size.
# The 'train_setup' method must be implemented by the provided class.
# The class must override the following function with a single scalar output:
#  - point_loss(self, x: torch.Tensor) -> float
# All exported methods must match the Python 3.8.15 expected behavior (no changes).
# The primary method should be a class or method decorated with @trace_method(
#    timeout=30.0, shape=(64, 3, 32, 32), datatype=torch.float)
# Supported PyTorch versions: 1024, 1024x, 1024x+bwd, 1024x+sh, 1024x+sh+bwd, 1126, 1126x, 1126x+bwd, 1126x+sh, 1126x+sh+bwd, 1152, 1152x, 1152x+bwd, 1152x+sh, 1152x+sh+bwd, 1156, 1156x, 1156x+bwd, 1156x+sh, 1156x+sh+bwd, 1170, 1170x, 1170x+bwd, 1170x+sh, 1170x+sh+bwd, 1173, 1173x, 1173x+bwd, 1173x+sh, 1173x+sh+bwd, 1280, 1280x, 1280x+bwd, 1280x+sh, 1280x+sh+bwd, 1281, 1281x, 1281x+bwd, 1281x+sh, 1281x+sh+bwd, 1496, 1496x, 1496x+bwd, 1496x+sh, 1496x+sh+bwd, 1700, 1700x, 1700x+bwd, 1700x+sh, 1700x+sh+bwd, 1750, 1750x, 1750x+bwd, 1750x+sh, 1750x+sh+bwd, 2000, 2000x, 2000x+bwd, 2000x+sh, 2000x+sh+bwd, 2001, 2001x, 2001x+bwd, 2001x+sh, 2001x+sh+bwd, 2002, 2002x, 2002x+bwd, 2002x+sh, 2002x+sh+bwd, 2003, 2003x, 2003x+bwd, 2003x+sh, 2003x+sh+bwd, 2004, 2004x, 2004x+bwd, 2004x+sh, 2004x+sh+bwd,