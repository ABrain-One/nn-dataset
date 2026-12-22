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

        self.use_resdiual = self.stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * self.expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * self.expand_ratio),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * self.expand_ratio, in_channels * self.expand_ratio, 3, stride, 1, groups=in_channels * self.expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * self.expand_ratio),
            nn.Conv2d(in_channels * self.expand_ratio, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.shortcut = nn.Sequential()
        if self.use_resdiual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        if self.use_resdiual:
            return self.conv(x) + self.shortcut(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256),
            Block(256, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes),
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
        return get_linear_complexity(self, (32, 32))

def get_linear_complexity(module, input_size):
    input_ = torch.rand(*input_size, device=module.device)
    flops = torch.profiler.profile(
        module,
        inputs=(input_,),
        custom_ops={Block},
        custom_op_handlers={Block: handle_block_ops},
        verbose=False
    )
    return flops.total_ops.item()

def handle_block_ops(module, input, output):
    batch_size = input[0].size(0)
    in_channels = input[0].size(1)
    out_channels = output.size(1)
    kernel_size = module.conv[0].kernel_size[0]
    stride = module.stride
    pad = module.conv[0].padding[0]

    # Conv2d (primary conv in block)
    ops_conv = (out_channels * in_channels * kernel_size ** 2) * batch_size
    # BatchNorm2d
    ops_bn = (out_channels * 2) * batch_size
    # ReLU6
    ops_act = out_channels * batch_size

    # Shortcut connection ops (for residual blocks only)
    if module.use_resdiual:
        ops_residual = in_channels * batch_size
    else:
        ops_residual = 0

    # Grouped convolution ops (for depthwise conv in block)
    if in_channels == out_channels:
        ops_gconv = (in_channels * pad * 2 + 1) * batch_size * out_channels
    else:
        ops_gconv = 0

    total_ops = ops_conv + ops_bn + ops_act + ops_residual + ops_gconv
    return torch.Tensor([total_ops])

def supported_hyperparameters():
    return {'lr', 'momentum'}