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
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     InvertedResidual(32, 32, 1, 3, 16),
            #     InvertedResidual(32, 64, 2, 3, 16),
            #     InvertedResidual(64, 64, 1, 3, 16)
            # )
            # ... repeat structure above for each block ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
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

# Helper class for inverted residual block (simplified)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_red):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self._expand_conv = None
        self._depthwise_conv = None
        self._project_conv = None

        self._input_channels = in_channels
        self._out_channels = out_channels
        self._expand_ratio = expand_ratio

        if self._expand_ratio != 1:
            self._expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels * expand_ratio),
                nn.ReLU6(inplace=True)
            )

        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=3,
                      stride=stride, padding=1, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True)
        )

        final_channels = in_channels * expand_ratio if out_channels_red else out_channels
        self._project_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, final_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.ReLU6(inplace=True)
        )

    def expand_residual(self, x):
        if self._expand_ratio != 1:
            return self._expand_conv(x)
        return x

    def depthwise_residual(self, x):
        return self._depthwise_conv(x)

    def project_residual(self, x):
        if self._expand_ratio != 1 and self._out_channels != self._input_channels:
            x = self._project_conv(x)
        return x

    def forward(self, x):
        x = self.expand_residual(x)
        x = self.depthwise_residual(x)
        if self.use_res_connect:
            x = x + self.project_residual(x)
        else:
            x = self.project_residual(x)
        return x

# Calculate the number of parameters
def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

Net.__sizeof__ = calculate_params