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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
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
            Block(128, 128, expansion=1),

            Block(128, 256, stride=2, expansion=4),
            Block(256, 256, expansion=1),
            Block(256, 256, expansion=1)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(256, 1024, 1, 1, 0),
            nn.BatchNorm2d(1024),
            nn.ReLU6(inplace=True),
            nn.Conv2d(1024, num_classes, 1, 1, 0)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.classifier(x)
        return x.flatten(1)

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
        return get_nn_params(self)

def get_nn_params(module):
    pp = 0
    for p in list(module.parameters()):
        nn = 1
        for s in list(p.size()):
            nn *= s
        pp += nn
    return pp

def estimate_flops(module, input_size):
    input_ = torch.randn(*input_size).to(next(module.parameters()).device)
    flops = FlopsCount(input_)
    module(input_)
    total_flops = flops.get_flops()
    return total_flops.item()

class FlopsCount(nn.Module):
    def __init__(self, input):
        super(FlopsCount, self).__init__()
        self.input_shape = input.shape
        self.input = None
        self.output = None

    def forward(self, input):
        self.input = input
        self.output = self.conv_forward(input)
        return self.output

    def conv_forward(self, input):
        batch_size = input.size()[0]
        input_shape = self.input_shape[1]
        output_shape = self.output.shape[2] * self.output.shape[3]
        flops = batch_size * input_shape * output_shape * self.weight.numel()
        return self.output

    def get_flops(self):
        return self.flops

def supported_hyperparameters():
    return {'lr', 'momentum'}