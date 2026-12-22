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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, n=3, s=1, r=16
            # e.g. InvertedResidual(32, 32, 1, 1)
            # No pretrained weights, so define the blocks here

            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            InvertedResidual(64, 64, 1, 1),
            InvertedResidual(64, 64, 1, 1),
            InvertedResidual(64, 64, 1, 1),

            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            InvertedResidual(128, 128, 1, 1),
            InvertedResidual(128, 128, 1, 1),
            InvertedResidual(128, 128, 1, 1),
            InvertedResidual(128, 128, 1, 1),

            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),
            InvertedResidual(256, 256, 1, 1),

            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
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
            self.optimizer.step()

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        layers.append(
            nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, padding=0, bias=False)
        )
        layers.append(nn.BatchNorm2d(in_channels * expand_ratio))
        layers.append(nn.ReLU6(inplace=True))

        hidden_channels = in_channels * expand_ratio
        layers.append(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        )
        layers.append(nn.BatchNorm2d(hidden_channels))
        layers.append(nn.ReLU6(inplace=True))

        layers.append(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, padding=0, bias=False)
        )
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Size and weight restrictions:
params = 500000
import torchvision.ops.misc as misc
import math

# Utility for layer estimation
def output_size(kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1):
    k = kernel_size + (dilation - 1) * (kernel_size - 1)
    return (math.floor((input_size - k + 2 * padding) / stride) + 1)

# Fixed block for layer estimation
class IntermediateLayerGetter(nn.ModuleDict):
    def __init__(self, model, return_layers):
        super(IntermediateLayerGetter, self).__init__()
        for name, module in model.named_children():
            self._register_module(name, module)
        self.return_layers = return_layers

    def _register_module(self, name, module):
        if name in self.return_layers:
            raise ValueError(f"Return layer {name} already registered!")
        self[name] = module

    def forward(self, x):
        out = {}
        for name, module in self.items():
            x = module(x)
            if name in self.return_layers:
                out[name] = x
        return out

# Layer estimator for the model
input_size = 32
input_channels = 3
model_size = (input_channels, input_size, input_size)
prm = {"lr": 0.01, "momentum": 0.9}
device = torch.device("cpu")

def compute_output_shape(out):
    global output_channels, output_height, output_width
    for v in out.values():
        if isinstance(v, torch.Tensor):
            output_channels = v.shape[1]
            output_height = v.shape[2]
            output_width = v.shape[3]

def check_model_size(m: nn.Module):
    intermediate_getter = IntermediateLayerGetter(m, return_layers={'0': '0'})
    inputs = torch.randn(1, input_channels, input_size, input_size)
    out = intermediate_getter(inputs)