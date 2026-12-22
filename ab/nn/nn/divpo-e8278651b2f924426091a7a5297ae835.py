import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise: bool = False):
        super().__init__()
        block_list = []
        block_list.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
        block_list.append(nn.BatchNorm2d(out_channels))
        block_list.append(nn.ReLU(inplace=True))
        if depthwise:
            block_list.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False))
        block_list.append(nn.BatchNorm2d(out_channels))
        block_list.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*block_list)

    def forward(self, x):
        return self.block(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            Block(32, 64, depthwise=True),
            Block(64, 64, depthwise=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block3 = nn.Sequential(
            Block(64, 128),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        y = self.stem(x)
        y = self.block1(y)
        y = self.block2(y)
        y = self.block3(y)
        y = y.view(y.size(0), -1)
        return self.classifier(y)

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

    def __add_int__(self, other):
        return self.size() * other


def __eq__(self, other):
    return self.size() == other


class _test_eq_(nn.Module):
    def __init__(self, x, y, w):
        super().__init__()
        if torch.cuda.is_available():
            x = x.cuda()
        self.v = torch.nn.Parameter(torch.empty(x.size(0), x.size(1) // 4, device=x.device))
        y = torch.nn.functional.pad(y, (0, 0, 0, 0, 0, 0, 0, 0), mode='constant')
        self.w = w
        self.v.data.copy_(x.view(x.size(0), x.size(1) // 4))

    def forward(self, z):
        return torch.matmul(self.v, z.t())

    def to_x(self):
        return torch.stack([torch.matmul(self.v, self.w.t())] * self.w.size(0))

    def to_y(self, z):
        return self.v


class _pad_test_eq_(_test_eq_):
    def __init__(self, x, y, w):
        super().__init__(x, y, w)
        self.x = torch.nn.Parameter(torch.empty(x.size(0), x.size(1) // 4, device=x.device))

    def forward(self, z):
        return super().forward(z)

    def to_x(self):
        return torch.stack([torch.matmul(self.v, self.w.t())] * self.w.size(0))

    def to_y(self, z):
        return self.v


class _pad_test_eq_2_(_pad_test_eq_):
    def __init__(self, x, y, w):
        super().__init__(x, y, w)
        self.x = torch.nn.Parameter(torch.empty(x.size(0), x.size(1) // 4, device=x.device))

    def forward(self, z):
        return torch.matmul(self.x, z.t())


class _pad_test_eq_3_(_pad_test_eq_2_):
    def __init__(self, x, y, w):
        super().__init__(x, y, w)
        self.x = torch.nn.Parameter(torch.empty(x.size(0), x.size(1) // 4, device=x.device))

    def forward(self, z):
        return torch.matmul(self.x, z.t())


class _test_eq_2_(nn.Module):
    def __init__(self, x, y, w):
        super().__init__()
        if torch.cuda.is_available():
            x = x.cuda()
        self.v = torch.nn.Parameter(torch.empty(x.size(0), x.size(1) // 4, device=x.device))
        y = torch.nn.functional.pad(y, (0, 0, 0, 0, 0, 0, 0, 0), mode='constant')
        self.w = w
        self.v.data.copy_(x.view(x.size(0), x.size(1) // 4))

    def forward(self, z):
        return torch.matmul(self.v, z.t())

    def to_x(self):
        return torch.stack([torch.matmul(self.v, self.w.t())] * self.w.size(0))

    def to_y(self, z):
        return self.v


class _test_eq_3_(nn.Module):
    def __init__(self, x, y, w):
        super().__init__()
        if torch.cuda.is_available():
            x = x.cuda()
        self.v = torch.nn.Parameter(torch.empty(x.size(0), x.size(1) // 4, device=x.device))
        y = torch.nn.functional.pad(y, (0, 0, 0, 0, 0, 0, 0, 0), mode='constant')
        self.w = w
        self.v.data.copy_(x.view(x.size(0), x.size(1) // 4))

    def forward(self, z):
        return torch.matmul(self.v, z.t())

    def to_x(self):
        return torch.stack