import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU6(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 2, 6)
        self.layer3 = self._make_layer(64, 128, 2, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, expansion):
        layers = [Block(in_channels, out_channels, expansion=expansion)]
        for _ in range(1, num_blocks):
            layers.append(Block(out_channels, out_channels, expansion=expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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

    def get_complexity(self):
        return get_nn_complexity_params(self, input_size=(32, 32, 3), verbose=False)[0]

def get_nn_complexity_params(net, input_size, verbose=True):
    """
    Courtesy: https://github.com/kuangliu/pytorch-cifar/blob/master/models/preact_resnet.py#L125
    This function is to compute the complexity of a network
    """
    flops = 0
    params = 0
    input_ = torch.autograd.Variable(torch.rand(input_size).cuda())
    net.eval()
    net.train()
    for module in net.modules():
        if verbose:
            print(module)
        if module.__class__.__name__.find('Conv') != -1:
            if module.__class__.__name__.find('Conv') != -1:
                flops += module.__class__.__name__ + \
                    '-(In: ' + str(module.in_channels) + ', Out: ' + str(module.out_channels) + ', Kernel Size: ' + str(
                        module.kernel_size) + ', stride: ' + str(module.stride) + ', Pad: ' + str(module.padding) + ')'
                params += module.weight.nelement()
        if module.__class__.__name__.find('Linear') != -1:
            flops += module.__class__.__name__ + \
                '-(In: ' + str(module.in_features) + ', Out: ' + str(module.out_features) + ')'
            params += module.weight.nelement()
        if module.__class__.__name__.find('BatchNorm') != -1:
            flops += module.__class__.__name__ + \
                '-(Dim: ' + str(module.num_features) + ')'
            params += module.weight.nelement()
    if verbose:
        print('Flops: ', flops)
        print('Params: ', params)
    return params, flops