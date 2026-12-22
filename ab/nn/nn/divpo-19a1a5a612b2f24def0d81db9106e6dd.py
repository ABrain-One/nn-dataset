import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=1),
            Block(32, 32, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.blocks = nn.Sequential(
            Block(32, 32, expansion=1),
            Block(32, 64, stride=2, expansion=4),
            Block(64, 64, expansion=4),
            Block(64, 128, stride=2, expansion=4),
            Block(128, 128, expansion=4),
            Block(128, 256, stride=2, expansion=4),
            Block(256, 256, expansion=4)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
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

# Here is the pre-defined 'get_param_groups' utility. You can use it to build a 'prm' object for your Net class:
class get_param_groups:
    def __init__(self, prm, lr, momentum):
        self.lr = lr
        self.momentum = momentum
        self.prm = prm

    def __call__(self, module, weight_decay):
        groups = [
            {'params': [], 'lr': self.lr, 'momentum': self.momentum},
            {'params': [], 'lr': self.prm.get('weight_decay', 0.0) * self.lr + self.lr, 'momentum': self.momentum},
        ]
        for m in module.modules():
            if not isinstance(m, torch.nn.BatchNorm2d):
                for p in m.parameters():
                    if p.requires_grad:
                        groups[0]['params'].append(p)
            if isinstance(m, torch.nn.Conv2d) and m.bias is not None and m.bias.requires_grad:
                groups[0]['params'].append(m.bias)
        return groups

def assert_no_grad_in_hook(self, module, input, output):
    assert not isinstance(output, torch.Tensor)

def supported_hyperparameters():
    return {'lr', 'momentum'}