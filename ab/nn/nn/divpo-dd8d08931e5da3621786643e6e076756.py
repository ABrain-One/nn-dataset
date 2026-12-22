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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            Block(32, 32, expansion=1),
            Block(32, 32, expansion=1),

            Block(32, 64, stride=2, expansion=4),
            Block(64, 64, expansion=1),
            Block(64, 64, expansion=1),

            Block(64, 128, stride=2, expansion=4),
            Block(128, 128, expansion=1),
            Block(128, 128, expansion=1),
            Block(128, 128, expansion=1)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes)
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
            momentum=prm.get('momentum', 0.9)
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

    def get_flops(self):
        return get_ops(self, (32, 32))

    def is_slow(self):
        complexity = self.get_complexity()
        flops = self.get_flops()
        return complexity > 70000000000 or flops > 70000000000

def get_linear_complexity(module, input_size):
    total_multiplications = 0
    total_additions = 0

    def conv_hook(module, input, output):
        kernel_size = module.kernel_size[0] * module.kernel_size[1] * module.in_channels
        out_height = output.size(2)
        out_width = output.size(3)
        total_multiplications += kernel_size * out_height * out_width
        total_additions += (out_height - 1) * (out_width - 1) * out_height * out_width

    def linear_hook(module, input, output):
        total_multiplications += module.weight.nelement()
        total_additions += module.bias.nelement()

    def activation_hook(module, input, output):
        total_additions += output.nelement()

    hooks = []

    for layer in module.children():
        layer_name = str(layer.__class__.__name__)
        if 'Conv' in layer_name:
            hooks.append(layer.register_forward_hook(conv_hook))
        elif 'Linear' in layer_name:
            hooks.append(layer.register_forward_hook(linear_hook))
        elif 'ReLU' in layer_name or 'ReLU6' in layer_name:
            hooks.append(layer.register_forward_hook(activation_hook))
        elif 'BatchNorm' in layer_name:
            hooks.append(layer.register_forward_hook(activation_hook))

    module(*input_size)

    for hook in hooks:
        hook.remove()

    total_ops = total_multiplications + total_additions
    return total_ops

def get_ops(module, input_size):
    total_ops = 0

    def hook(module, input, output):
        non_zero_elems = torch.ne(output, 0).sum().item()
        output_size = output.numel()
        total_ops += (output_size - non_zero_elems)

    hooks = []

    for layer in module.children():
        layer_name = str(layer.__class__.__name__)
        if 'Conv' in layer_name or 'Linear' in layer_name:
            hooks.append(layer.register_forward_hook(hook))
        elif 'ReLU' in layer_name or 'ReLU6' in layer_name:
            hooks.append(layer.register_forward_hook(hook))
        elif 'BatchNorm' in layer_name:
            hooks.append(layer.register_forward_hook(hook))

    module(*input_size)

    for hook in hooks:
        hook.remove()

    return total_ops