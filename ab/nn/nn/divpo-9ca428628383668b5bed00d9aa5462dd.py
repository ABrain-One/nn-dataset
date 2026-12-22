import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_residual = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride, 1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2),
            Block(32, 32, 1),

            Block(32, 64, 2, 6),
            Block(64, 64, 1),

            Block(64, 128, 2, 6),
            Block(128, 128, 1),

            Block(128, 256, 2, 6),
            nn.Sequential(
                nn.Conv2d(256, 256, 3, 1, 1, groups=256, bias=False),
                nn.BatchNorm2d(256),
                nn.Conv2d(256, out_channels=512, kernel_size=1, bias=False),
                nn.BatchNorm2d(512)
            )
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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

    def get_complexity(self):
        return get_flops(self, tuple(in_shape[1:] for in_shape in self.input_resolution))

def get_flops(model, input_resolution):
    from torchvision.models.utils import _log_api_usage_once
    _log_api_usage_once(model)
    input_resolution = [(1, *input_resolution)]  # fake batch size for FLOPs calculation
    input = torch.empty(input_resolution)
    flops = 0
    was_training = model.training
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.ReLU, nn.MaxPool2d)):
            if isinstance(module, nn.Conv2d):
                if module.groups == module._orig_conv_kwargs['in_channels']:  # depthwise conv
                    flops += module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                else:
                    flops += module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                    flops += module.in_channels * module.groups * module.kernel_size[0] * module.kernel_size[1]
            elif isinstance(module, nn.Linear):
                flops += module.in_features * module.out_features
            elif isinstance(module, nn.ReLU):
                flops += module.in_features
            elif isinstance(module, nn.MaxPool2d):
                flops += module.kernel_size[0] * module.kernel_size[1] * module.in_channels
        if isinstance(module, Block):
            flops += module.conv(input).shape[0] * module.conv(input).shape[1] * module.conv(input).shape[2] * module.conv(input).shape[3]
    if was_training:
        model.train()
    return flops