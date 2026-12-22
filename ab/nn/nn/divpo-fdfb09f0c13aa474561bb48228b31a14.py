import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 64, stride=1)
        self.layer2 = Block(64, 128, stride=2)
        self.layer3 = Block(128, 256, stride=2)
        self.layer4 = Block(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __next__(self):
        raise StopIteration

def check_shape(shape):
    assert isinstance(shape, tuple)
    assert len(shape) == 4
    assert shape[1] in {1, 3}

def get_equivalent_kernel_size(kernel_size: int):
    return kernel_size

class Sobel(nn.Module):
    def __init__(self, mode: str = 'valid'):
        super(Sobel, self).__init__()
        assert mode in {'valid', 'same'}
        self.mode = mode
        self.sobel_x = nn.Conv2d(in_channels=1,
                                 out_channels=1,
                                 kernel_size=get_equivalent_kernel_size(3),
                                 stride=1,
                                 padding=1,
                                 groups=1,
                                 bias=False)
        self.sobel_y = nn.Conv2d(in_channels=1,
                                 out_channels=1,
                                 kernel_size=get_equivalent_kernel_size(3),
                                 stride=1,
                                 padding=1,
                                 groups=1,
                                 bias=False)
        self.sobel_x.weight.data.fill_(0.)
        self.sobel_y.weight.data.fill_(0.)

        self._set_kernel()

    def _set_kernel(self):
        sobel_x = torch.Tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]])
        sobel_y = torch.Tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]])
        self.sobel_x.weight.data[:, 0, :, :] = sobel_x
        self.sobel_y.weight.data[:, 0, :, :] = sobel_y

    def forward(self, x):
        if self.mode == 'same':
            x = F.pad(x, (1, 1, 1, 1), mode='constant', value=0.)
        x_sobel_x = self.sobel_x(x)
        x_sobel_y = self.sobel_y(x)
        return torch.abs(x_sobel_x) + torch.abs(x_sobel_y)

class Sobel_RGB(nn.Module):
    def __init__(self, mode: str = 'valid'):
        super(Sobel_RGB, self).__init__()
        assert mode in {'valid', 'same'}
        self.sobel = Sobel(mode=mode)

    def forward(self, x):
        assert x.size(1) == 3
        sobel_x_y = self.sobel(x)
        sobel_r = self.sobel(x[:, 0:1, :, :])
        sobel_g = self.sobel(x[:, 1:2, :, :])
        sobel_b = self.sobel(x[:, 2:3, :, :])
        return torch.cat((sobel_r, sobel_g, sobel_b, sobel_x_y), dim=1)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def is_2d(x):
    return isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], int) and isinstance(x[1], int)

def validate_params(prm):
    if 'size' in prm:
        x = prm['size']
        assert is_2d(x)
        assert x[0] > 0
        assert x[1] > 0
    else:
        prm['size'] = (32, 32)
    assert isinstance(prm['channels'], int)
    assert prm['channels'] > 0
    assert isinstance(prm['num_classes'], int)
    assert prm['num_classes'] > 0
    assert isinstance(prm['lr'], (int, float))
    assert isinstance(prm['momentum'], (int, float))

def train_setup(model, prm):
    validate_params(prm)
    model.features = nn.Sequential(
        nn.Conv2d(in_channels=3, out_channels=prm['channels'], kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        Sobel_RGB(mode='same'),
        nn.AdaptiveAvgPool2d(prm['size']),
        nn.Flatten()
    )
    model.classifier = nn.Linear(prm['channels'] * prm['size'][0] * prm['size'][1] + 3, prm['num_classes'])
    model.to('cpu')
    model.criteria = (nn.CrossEntropyLoss(),)